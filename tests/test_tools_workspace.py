"""Tests for ToolRegistry execution and workspace filesystem tools."""

import pytest

from app.models.errors import (
    ApprovalRequiredError,
    SecurityViolationError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
    WorkspaceBoundaryError,
)
from app.security import RiskLevel, SecurityPolicy, WorkspaceGuard
from app.tools import BaseTool, ToolRegistry, create_default_tool_registry
from pydantic import BaseModel, Field


class _DummyArgs(BaseModel):
    value: str = Field(min_length=1)


class _HighRiskTool(BaseTool):
    name = "risky_op"
    description = "Simulated high-risk operation."
    risk_level = RiskLevel.HIGH
    input_schema = _DummyArgs

    def execute(self, args: BaseModel) -> dict[str, str]:
        return {"ok": _DummyArgs.model_validate(args).value}


class _CriticalTool(BaseTool):
    name = "critical_op"
    description = "Simulated critical denied operation."
    risk_level = RiskLevel.CRITICAL
    input_schema = _DummyArgs

    def execute(self, args: BaseModel) -> dict[str, str]:
        return {"ok": _DummyArgs.model_validate(args).value}


def _make_policy(tmp_path, *, require_approval: bool = True) -> SecurityPolicy:
    return SecurityPolicy(
        workspace_guard=WorkspaceGuard(tmp_path),
        require_approval_for_risky_ops=require_approval,
    )


def test_workspace_tools_lifecycle(tmp_path) -> None:
    """Create, list, read, and edit files strictly within the workspace."""
    policy = _make_policy(tmp_path)
    registry = create_default_tool_registry(policy)

    # Create a nested file
    create_res = registry.execute(
        "create_file",
        {"path": "src/hello.py", "content": "def greet():\n    return 'hi'\n"},
    )
    assert create_res["path"] == "src/hello.py"
    assert create_res["created"] is True

    # List files
    list_res = registry.execute("list_files", {"directory": "."})
    paths = [entry["path"] for entry in list_res["entries"]]
    assert "src" in paths
    assert "src/hello.py" in paths

    # Read file slice
    read_res = registry.execute("read_file", {"path": "src/hello.py", "start_line": 2, "end_line": 2})
    assert read_res["content"] == "    return 'hi'"
    assert read_res["total_lines"] == 2

    # Edit file
    edit_res = registry.execute(
        "edit_file",
        {"path": "src/hello.py", "target": "'hi'", "replacement": "'hello world'"},
    )
    assert edit_res["replacements"] == 1

    updated = registry.execute("read_file", {"path": "src/hello.py"})
    assert "hello world" in updated["content"]


def test_workspace_tools_block_traversal_and_sensitive_files(tmp_path) -> None:
    """Workspace tools enforce WorkspaceGuard and protected path rules."""
    (tmp_path / ".env").write_text("DEVPILOT_GEMINI_API_KEY=secret123", encoding="utf-8")
    (tmp_path / ".env.example").write_text("DEVPILOT_GEMINI_API_KEY=", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]", encoding="utf-8")

    policy = _make_policy(tmp_path)
    registry = create_default_tool_registry(policy)

    # .env and .git must be excluded from listings
    listed = registry.execute("list_files", {"directory": "."})
    listed_paths = {e["path"] for e in listed["entries"]}
    assert ".env" not in listed_paths
    assert ".git" not in listed_paths
    assert ".env.example" in listed_paths

    # Direct access to .env or .git must be rejected
    with pytest.raises(SecurityViolationError):
        registry.execute("read_file", {"path": ".env"})

    with pytest.raises(SecurityViolationError):
        registry.execute("create_file", {"path": ".env.production", "content": "SECRET=1"})

    with pytest.raises(SecurityViolationError):
        registry.execute("read_file", {"path": ".git/config"})

    # Path traversal outside workspace must be rejected
    with pytest.raises(WorkspaceBoundaryError):
        registry.execute("read_file", {"path": "../secret.txt"})

    with pytest.raises(WorkspaceBoundaryError):
        registry.execute("create_file", {"path": "../evil.py", "content": "x = 1"})


def test_workspace_tools_validation_and_error_cases(tmp_path) -> None:
    """Tools reject invalid arguments, duplicate creates without overwrite, and ambiguous edits."""
    policy = _make_policy(tmp_path)
    registry = create_default_tool_registry(policy)

    registry.execute("create_file", {"path": "dup.txt", "content": "foo\nfoo\n"})

    with pytest.raises(ToolExecutionError):
        registry.execute("create_file", {"path": "dup.txt", "content": "bar"})

    with pytest.raises(ToolExecutionError):
        registry.execute("edit_file", {"path": "dup.txt", "target": "foo", "replacement": "baz"})

    with pytest.raises(ToolExecutionError):
        registry.execute("edit_file", {"path": "dup.txt", "target": "missing", "replacement": "baz"})

    with pytest.raises(ToolValidationError):
        registry.execute("read_file", {"path": "dup.txt", "start_line": 5, "end_line": 2})

    with pytest.raises(ToolNotFoundError):
        registry.execute("nonexistent_tool", {})


def test_registry_enforces_security_policy_risk_gates(tmp_path) -> None:
    """ToolRegistry enforces approval gating for HIGH risk and denies CRITICAL tools."""
    policy = _make_policy(tmp_path, require_approval=True)
    registry = ToolRegistry(security_policy=policy)
    registry.register(_HighRiskTool())
    registry.register(_CriticalTool())

    with pytest.raises(ApprovalRequiredError):
        registry.execute("risky_op", {"value": "run"})

    assert registry.execute("risky_op", {"value": "run"}, approved=True) == {"ok": "run"}

    with pytest.raises(SecurityViolationError):
        registry.execute("critical_op", {"value": "run"}, approved=True)
