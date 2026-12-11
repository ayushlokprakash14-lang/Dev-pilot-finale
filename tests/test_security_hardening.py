"""Phase 4 security tests: approval controls, workspace containment, and path hardening."""

import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.agent import (
    AgentOrchestrator,
    AgentPlanner,
    AgentState,
    ConversationMessage,
    ExecutionPlan,
    PlannedToolCall,
    PlannerTurn,
)
from app.config import Settings
from app.main import create_app
from app.models.errors import DevPilotError, SecurityViolationError, WorkspaceBoundaryError
from app.security import SecurityPolicy, WorkspaceGuard, redact_secrets
from app.tools import ToolMetadata, create_default_tool_registry


class _DeleteThenEditPlanner(AgentPlanner):
    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary="Delete target", steps=["Delete victim.txt"])

    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        if len(history) == 1:
            return PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="delete_file", arguments={"path": "victim.txt"})
                ]
            )
        return PlannerTurn(is_complete=True, final_answer="Deleted victim.txt.")


def test_approval_cannot_be_reused_or_substituted(tmp_path) -> None:
    """Client cannot reuse an approval_id or substitute a different tool/arguments."""
    victim = tmp_path / "victim.txt"
    victim.write_text("important", encoding="utf-8")
    decoy = tmp_path / "decoy.txt"
    decoy.write_text("untouched", encoding="utf-8")

    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        require_approval_for_risky_ops=True,
    )
    app = create_app(settings)
    app.state.planner_factory = lambda _settings: _DeleteThenEditPlanner()
    client = TestClient(app)

    run_id = client.post("/api/v1/agent/runs", json={"objective": "Delete victim.txt"}).json()[
        "run_id"
    ]

    # Wait until paused for approval
    paused = None
    for _ in range(100):
        res = client.get(f"/api/v1/agent/runs/{run_id}").json()
        if res["status"] == AgentState.AWAITING_APPROVAL:
            paused = res
            break
    assert paused is not None
    approval_id = paused["pending_approval"]["approval_id"]

    # Attempt to substitute a different tool/arguments in the approval payload -> rejected (422)
    substituted = client.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={
            "approval_id": approval_id,
            "decision": "approve",
            "tool": "create_file",
            "arguments": {"path": "pwned.txt", "content": "evil"},
        },
    )
    assert substituted.status_code == 422
    assert substituted.json()["error"]["code"] == "VALIDATION_ERROR"
    assert not (tmp_path / "pwned.txt").exists()
    assert victim.exists()

    # Legitimate approval executes ONLY the server-stored pending delete_file call
    ok = client.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": approval_id, "decision": "approve"},
    )
    assert ok.status_code == 200

    # Wait for completion
    completed = None
    for _ in range(100):
        res = client.get(f"/api/v1/agent/runs/{run_id}").json()
        if res["status"] in {AgentState.COMPLETED, AgentState.FAILED}:
            completed = res
            break
    assert completed is not None
    assert completed["status"] == AgentState.COMPLETED
    assert not victim.exists()
    assert decoy.read_text(encoding="utf-8") == "untouched"

    # Reusing the same approval_id must be rejected
    reused = client.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": approval_id, "decision": "approve"},
    )
    assert reused.status_code == 409
    assert reused.json()["error"]["code"] in {"APPROVAL_ALREADY_USED", "INVALID_RUN_STATE"}


def test_direct_resume_rejects_reused_approval_token(tmp_path) -> None:
    """AgentOrchestrator.resume_session rejects reuse of an already consumed approval_id."""
    victim = tmp_path / "victim.txt"
    victim.write_text("data", encoding="utf-8")

    settings = Settings(workspace_root=tmp_path, require_approval_for_risky_ops=True)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path), require_approval_for_risky_ops=True)
    registry = create_default_tool_registry(policy)
    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=_DeleteThenEditPlanner(),
    )

    session = orchestrator.start_session("Delete victim.txt")
    assert session.status == AgentState.AWAITING_APPROVAL
    approval_id = session.pending_approval["approval_id"]

    resumed = orchestrator.resume_session(session, approval_id=approval_id, decision="approve")
    assert resumed.status == AgentState.COMPLETED

    with pytest.raises(DevPilotError) as exc_info:
        orchestrator.resume_session(resumed, approval_id=approval_id, decision="approve")
    assert exc_info.value.error_code == "APPROVAL_ALREADY_USED"


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.txt",
        "..\\outside.txt",
        "nested\\..\\..\\outside.txt",
        "C:\\Windows\\System32\\config",
        "nested/../../outside.txt",
        "bad\x00path.txt",
        "file.txt::$DATA",
    ],
)
def test_workspace_guard_blocks_traversal_null_bytes_and_ads(tmp_path, bad_path: str) -> None:
    """WorkspaceGuard rejects traversal, null bytes, and NTFS alternate data streams."""
    guard = WorkspaceGuard(tmp_path)
    with pytest.raises(WorkspaceBoundaryError) as exc_info:
        guard.resolve_path(bad_path)
    # Must not reveal resolved host workspace path
    assert str(tmp_path.resolve()) not in exc_info.value.message


def test_workspace_guard_blocks_external_absolute_path_without_leaking_root(tmp_path) -> None:
    """External absolute paths are rejected without leaking workspace_root details."""
    outside = tmp_path.parent / "host_secret.txt"
    guard = WorkspaceGuard(tmp_path)

    with pytest.raises(WorkspaceBoundaryError) as exc_info:
        guard.resolve_path(outside)

    assert str(tmp_path.resolve()) not in exc_info.value.message
    assert str(outside) not in str(exc_info.value.details or "")


@pytest.mark.parametrize(
    "protected_path",
    [
        ".env",
        ".env.local",
        ".env.production",
        ".env.",
        ".env ",
        ".git",
        ".git/HEAD",
        ".git/config",
        ".git /config",
    ],
)
def test_security_policy_blocks_protected_paths_and_normalization_tricks(
    tmp_path, protected_path: str
) -> None:
    """SecurityPolicy blocks .env, .git, and Windows trailing-dot/space variants."""
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    with pytest.raises(SecurityViolationError):
        policy.validate_workspace_path(protected_path)


def test_symlink_escape_is_blocked_when_supported_by_os(tmp_path) -> None:
    """Symlinks pointing outside workspace or to .env must be blocked."""
    outside_dir = tmp_path.parent / f"outside_{tmp_path.name}"
    outside_dir.mkdir(exist_ok=True)
    outside_file = outside_dir / "host_secret.txt"
    outside_file.write_text("top-secret", encoding="utf-8")

    (tmp_path / ".env").write_text("DEVPILOT_GEMINI_API_KEY=secret", encoding="utf-8")
    escape_link = tmp_path / "escape_link.txt"
    env_link = tmp_path / "alias.txt"

    try:
        os.symlink(outside_file, escape_link)
        os.symlink(tmp_path / ".env", env_link)
    except OSError:
        pytest.skip("OS user does not hold symlink creation privilege on Windows.")

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    with pytest.raises(WorkspaceBoundaryError):
        registry.execute("read_file", {"path": "escape_link.txt"})

    with pytest.raises(SecurityViolationError):
        registry.execute("read_file", {"path": "alias.txt"})

    listed = registry.execute("list_files", {"directory": "."})
    listed_paths = {entry["path"] for entry in listed["entries"]}
    assert "escape_link.txt" not in listed_paths
    assert "alias.txt" not in listed_paths


def test_workspace_guard_rejects_resolved_symlink_escape_via_mock(tmp_path, monkeypatch) -> None:
    """Deterministic symlink escape test verifying containment check after Path.resolve()."""
    outside_resolved = (tmp_path.parent / "escaped_target.txt").resolve()
    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "sneaky_link.txt":
            return outside_resolved
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    with pytest.raises(WorkspaceBoundaryError):
        registry.execute("read_file", {"path": "sneaky_link.txt"})


def test_redact_secrets_masks_bearer_url_and_assignment_tokens() -> None:
    """redact_secrets scrubs raw keys, Google AIza keys, Bearer tokens, and query params."""
    raw_secret = "custom-secret-token-xyz"
    text = (
        f"Failed calling https://api.example.com/v1?key={raw_secret} "
        f"with Authorization: Bearer my-bearer-secret-999 and api_key=abcd123456 "
        "and AIzaFakeGoogleKey123456789012345"
    )
    scrubbed = redact_secrets(text, extra_secrets=(raw_secret,))

    assert raw_secret not in scrubbed
    assert "my-bearer-secret-999" not in scrubbed
    assert "abcd123456" not in scrubbed
    assert "AIzaFakeGoogleKey" not in scrubbed
