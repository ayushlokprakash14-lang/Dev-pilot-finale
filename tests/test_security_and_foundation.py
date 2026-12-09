"""Tests for foundational security boundaries, tool validation, and orchestrator stub."""

import pytest
from pydantic import BaseModel, Field

from app.agent import AgentOrchestrator
from app.config import Settings
from app.models.errors import (
    ConfigurationError,
    SecurityViolationError,
    ToolValidationError,
    WorkspaceBoundaryError,
)
from app.security import OperationDecision, RiskLevel, SecurityPolicy, WorkspaceGuard
from app.tools import BaseTool, ToolRegistry


class _EchoInput(BaseModel):
    message: str = Field(min_length=1)


class _EchoTool(BaseTool):
    name = "echo"
    description = "Echo a message for registry validation testing."
    risk_level = RiskLevel.LOW
    input_schema = _EchoInput

    def execute(self, args: BaseModel) -> dict[str, str]:
        validated = _EchoInput.model_validate(args)
        return {"echo": validated.message}


def test_workspace_guard_allows_contained_path_and_blocks_traversal(tmp_path) -> None:
    """WorkspaceGuard permits paths inside workspace_root and blocks escapes."""
    guard = WorkspaceGuard(tmp_path)
    nested = guard.resolve_path("src/app.py")
    assert nested == (tmp_path / "src" / "app.py").resolve()

    with pytest.raises(WorkspaceBoundaryError):
        guard.resolve_path("../outside.txt")

    outside_abs = tmp_path.parent / "outside_abs.txt"
    with pytest.raises(WorkspaceBoundaryError):
        guard.resolve_path(outside_abs)


def test_security_policy_gates_risky_operations_and_commands(tmp_path) -> None:
    """SecurityPolicy enforces approval gates and rejects unapproved executables."""
    policy = SecurityPolicy(
        workspace_guard=WorkspaceGuard(tmp_path),
        require_approval_for_risky_ops=True,
    )

    assert policy.evaluate_risk(RiskLevel.LOW) == OperationDecision.ALLOW
    assert policy.evaluate_risk(RiskLevel.HIGH) == OperationDecision.REQUIRE_APPROVAL
    assert policy.evaluate_risk(RiskLevel.CRITICAL) == OperationDecision.DENY
    assert policy.validate_command_executable("pytest") == "pytest"

    with pytest.raises(SecurityViolationError):
        policy.validate_command_executable("bash")


def test_tool_registry_validates_arguments(tmp_path) -> None:
    """ToolRegistry registers tools and validates input schemas."""
    registry = ToolRegistry()
    tool = _EchoTool()
    registry.register(tool)

    assert len(registry.list_metadata()) == 1
    validated = registry.get("echo").validate_args({"message": "hello"})
    assert registry.get("echo").execute(validated) == {"echo": "hello"}

    with pytest.raises(ToolValidationError):
        registry.get("echo").validate_args({"message": ""})


def test_orchestrator_requires_gemini_key_without_injected_planner(tmp_path) -> None:
    """AgentOrchestrator requires Gemini configuration when no custom planner is supplied."""
    settings = Settings(workspace_root=tmp_path, gemini_api_key=None)
    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=ToolRegistry(),
        security_policy=SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path)),
    )

    with pytest.raises(ConfigurationError):
        orchestrator.run("Inspect repository")
