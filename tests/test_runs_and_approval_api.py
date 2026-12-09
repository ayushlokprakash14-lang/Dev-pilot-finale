"""End-to-end API tests for frontend serving, workspace endpoints, runs, and approvals."""

import time

from fastapi.testclient import TestClient
import pytest

from app.agent import (
    AgentPlanner,
    AgentState,
    ConversationMessage,
    ExecutionPlan,
    PlannedToolCall,
    PlannerTurn,
)
from app.config import Settings
from app.main import create_app
from app.models.errors import ApprovalRequiredError, SecurityViolationError, WorkspaceBoundaryError
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import ToolMetadata, create_default_tool_registry


class _AsyncCreatePlanner(AgentPlanner):
    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary="Inspect and create", steps=["List files", "Create notes.md"])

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
                tool_calls=[PlannedToolCall(name="list_files", arguments={"directory": "."})]
            )
        if len(history) == 3:
            return PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "notes.md", "content": "# Verified Notes\n"},
                    )
                ]
            )
        return PlannerTurn(is_complete=True, final_answer="Created notes.md.")


class _HighRiskDeletePlanner(AgentPlanner):
    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary="Remove stale file", steps=["Delete obsolete.txt"])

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
                    PlannedToolCall(name="delete_file", arguments={"path": "obsolete.txt"})
                ]
            )
        return PlannerTurn(is_complete=True, final_answer="Deleted obsolete.txt safely.")


def _poll_until_settled(client: TestClient, run_id: str, timeout_s: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/agent/runs/{run_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in {"completed", "failed", "awaiting_approval"}:
            return body
        time.sleep(0.03)
    raise AssertionError(f"Run {run_id} did not settle within {timeout_s}s")


def test_frontend_and_system_info_endpoints(tmp_path) -> None:
    """GET /, static assets, and /api/v1/system/info work without leaking secrets."""
    secret = "AIzaSuperSecretFrontendCheck123456"
    (tmp_path / "sample.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text(f"DEVPILOT_GEMINI_API_KEY={secret}", encoding="utf-8")

    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        gemini_api_key=secret,
    )
    client = TestClient(create_app(settings))

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "DevPilot" in root_res.text

    css_res = client.get("/static/styles.css")
    assert css_res.status_code == 200

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200

    info_res = client.get("/api/v1/system/info")
    assert info_res.status_code == 200
    assert secret not in info_res.text
    info = info_res.json()
    assert info["gemini_configured"] is True
    assert info["workspace_root"] == str(tmp_path.resolve())
    assert any(t["name"] == "delete_file" and t["risk_level"] == "high" for t in info["tools"])

    # Workspace file endpoints must respect SecurityPolicy & WorkspaceGuard
    files_res = client.get("/api/v1/workspace/files")
    assert files_res.status_code == 200
    paths = [e["path"] for e in files_res.json()["entries"]]
    assert "sample.py" in paths
    assert ".env" not in paths

    read_ok = client.get("/api/v1/workspace/file", params={"path": "sample.py"})
    assert read_ok.status_code == 200
    assert read_ok.json()["content"] == "x = 1"

    read_env = client.get("/api/v1/workspace/file", params={"path": ".env"})
    assert read_env.status_code == 403
    assert read_env.json()["error"]["code"] == "SECURITY_VIOLATION"

    read_escape = client.get("/api/v1/workspace/file", params={"path": "../outside.txt"})
    assert read_escape.status_code == 403
    assert read_escape.json()["error"]["code"] == "WORKSPACE_BOUNDARY_VIOLATION"


def test_async_run_completes_with_disk_verification(tmp_path) -> None:
    """POST /api/v1/agent/runs executes asynchronously and passes disk verification."""
    settings = Settings(environment="test", workspace_root=tmp_path)
    app = create_app(settings)
    app.state.planner_factory = lambda _settings: _AsyncCreatePlanner()
    client = TestClient(app)

    start_res = client.post("/api/v1/agent/runs", json={"objective": "Create notes.md"})
    assert start_res.status_code == 202
    run_id = start_res.json()["run_id"]
    assert run_id

    settled = _poll_until_settled(client, run_id)
    assert settled["status"] == AgentState.COMPLETED
    assert settled["verified"] is True
    assert settled["modified_files"] == ["notes.md"]
    assert settled["verification_results"][0]["status"] == "passed"
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == "# Verified Notes\n"

    listed = client.get("/api/v1/agent/runs")
    assert listed.status_code == 200
    assert any(item["run_id"] == run_id for item in listed.json())


def test_approval_workflow_approve_and_resume_execution(tmp_path) -> None:
    """HIGH-risk delete_file pauses in AWAITING_APPROVAL and executes only after approval."""
    target = tmp_path / "obsolete.txt"
    target.write_text("stale content", encoding="utf-8")

    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        require_approval_for_risky_ops=True,
    )
    app = create_app(settings)
    app.state.planner_factory = lambda _settings: _HighRiskDeletePlanner()
    client = TestClient(app)

    start_res = client.post("/api/v1/agent/runs", json={"objective": "Delete obsolete.txt"})
    assert start_res.status_code == 202
    run_id = start_res.json()["run_id"]

    paused = _poll_until_settled(client, run_id)
    assert paused["status"] == AgentState.AWAITING_APPROVAL
    assert paused["pending_approval"]["tool"] == "delete_file"
    assert paused["pending_approval"]["risk_level"] == "high"
    # Critical check: file must NOT be deleted before explicit authorization
    assert target.exists()

    approval_id = paused["pending_approval"]["approval_id"]

    # Wrong approval token must be rejected cleanly
    mismatch_res = client.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": "wrong-id", "decision": "approve"},
    )
    assert mismatch_res.status_code == 409
    assert mismatch_res.json()["error"]["code"] == "APPROVAL_MISMATCH"
    assert target.exists()

    # Valid approval resumes execution and verifies deletion on disk
    approve_res = client.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": approval_id, "decision": "approve", "reason": "Confirmed stale"},
    )
    assert approve_res.status_code == 200

    completed = _poll_until_settled(client, run_id)
    assert completed["status"] == AgentState.COMPLETED
    assert completed["verified"] is True
    assert completed["modified_files"] == ["obsolete.txt"]
    assert not target.exists()
    assert completed["verification_results"][0]["status"] == "passed"


def test_approval_workflow_reject_halts_safely(tmp_path) -> None:
    """Rejecting an approval halts execution and leaves workspace files untouched."""
    target = tmp_path / "obsolete.txt"
    target.write_text("keep me", encoding="utf-8")

    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        require_approval_for_risky_ops=True,
    )
    app = create_app(settings)
    app.state.planner_factory = lambda _settings: _HighRiskDeletePlanner()
    client = TestClient(app)

    run_id = client.post("/api/v1/agent/runs", json={"objective": "Delete obsolete.txt"}).json()[
        "run_id"
    ]
    paused = _poll_until_settled(client, run_id)
    approval_id = paused["pending_approval"]["approval_id"]

    reject_res = client.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": approval_id, "decision": "reject", "reason": "File still needed"},
    )
    assert reject_res.status_code == 200
    body = reject_res.json()
    assert body["status"] == AgentState.FAILED
    assert body["verified"] is False
    assert "rejected by user" in body["error"].lower()
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "keep me"


def test_runs_endpoint_error_cases(tmp_path) -> None:
    """Missing API key, unknown run_id, and blank objective return structured errors."""
    settings = Settings(environment="test", workspace_root=tmp_path, gemini_api_key=None)
    client = TestClient(create_app(settings))

    missing_key_res = client.post("/api/v1/agent/runs", json={"objective": "Inspect project"})
    assert missing_key_res.status_code == 500
    assert missing_key_res.json()["error"]["code"] == "CONFIGURATION_ERROR"

    blank_res = client.post("/api/v1/agent/runs", json={"objective": "   "})
    assert blank_res.status_code == 422
    assert blank_res.json()["error"]["code"] == "VALIDATION_ERROR"

    not_found_res = client.get("/api/v1/agent/runs/unknown-run-id")
    assert not_found_res.status_code == 404
    assert not_found_res.json()["error"]["code"] == "RUN_NOT_FOUND"


def test_delete_file_tool_enforces_approval_and_boundaries(tmp_path) -> None:
    """DeleteFileTool requires approval and respects WorkspaceGuard/SecurityPolicy."""
    (tmp_path / "temp.txt").write_text("temp", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    policy = SecurityPolicy(
        workspace_guard=WorkspaceGuard(tmp_path),
        require_approval_for_risky_ops=True,
    )
    registry = create_default_tool_registry(policy)

    with pytest.raises(ApprovalRequiredError):
        registry.execute("delete_file", {"path": "temp.txt"})

    with pytest.raises(SecurityViolationError):
        registry.execute("delete_file", {"path": ".env"}, approved=True)

    with pytest.raises(WorkspaceBoundaryError):
        registry.execute("delete_file", {"path": "../outside.txt"}, approved=True)

    res = registry.execute("delete_file", {"path": "temp.txt"}, approved=True)
    assert res == {"path": "temp.txt", "deleted": True}
    assert not (tmp_path / "temp.txt").exists()
