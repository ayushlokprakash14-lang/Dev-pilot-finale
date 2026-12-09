"""Security, persistence, isolation, and end-to-end tests for configurable workspace selection."""

import os
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import pytest

from app.agent import (
    AgentOrchestrator,
    AgentPlanner,
    AgentSession,
    AgentState,
    ConversationMessage,
    ExecutionPlan,
    PlannedToolCall,
    PlannerTurn,
    RunManager,
    SQLiteRunStore,
)
from app.config import Settings
from app.main import create_app
from app.models.errors import DevPilotError
from app.security import SecurityPolicy, WorkspaceGuard, validate_workspace_directory
from app.tools import ToolMetadata, create_default_tool_registry
from app.verification import ObjectiveVerifier, VerificationStatus


class _ScriptedPlanner(AgentPlanner):
    """Deterministic multi-turn planner returning queued tool turns."""

    def __init__(self, turns: list[PlannerTurn]) -> None:
        self._turns = list(turns)
        self._index = 0

    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary=f"Execute: {objective[:60]}", steps=["Run tools", "Verify"])

    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        turn = self._turns[self._index]
        self._index += 1
        return turn


def _wait_for_status(client: TestClient, run_id: str, targets: set[str], timeout_s: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/agent/runs/{run_id}")
        assert res.status_code == 200
        data = res.json()
        if data["status"] in targets:
            return data
        time.sleep(0.02)
    raise AssertionError(f"Run {run_id} did not reach {targets}")


def test_switch_between_two_valid_workspaces_and_tool_verifier_alignment(tmp_path) -> None:
    """Switching workspaces updates file tools, ObjectiveVerifier, verify_workspace, and new runs."""
    ws_a = tmp_path / "workspace_a"
    ws_b = tmp_path / "workspace_b"
    ws_a.mkdir()
    ws_b.mkdir()
    (ws_a / "alpha.txt").write_text("from A\n", encoding="utf-8", newline="\n")
    (ws_b / "beta.txt").write_text("from B\n", encoding="utf-8", newline="\n")

    settings = Settings(environment="test", workspace_root=ws_a)
    app = create_app(settings)
    client = TestClient(app)

    # Initial workspace is ws_a
    ws_info = client.get("/api/v1/workspace")
    assert ws_info.status_code == 200
    assert ws_info.json()["workspace_root"] == str(ws_a.resolve())
    assert ws_info.json()["can_switch"] is True

    files_a = [e["path"] for e in client.get("/api/v1/workspace/files").json()["entries"]]
    assert "alpha.txt" in files_a
    assert "beta.txt" not in files_a

    # Run 1 in ws_a
    app.state.planner_factory = lambda _s: _ScriptedPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "created_in_a.txt", "content": "artifact A\n"},
                    )
                ]
            ),
            PlannerTurn(is_complete=True, final_answer="Created created_in_a.txt."),
        ]
    )
    start1 = client.post("/api/v1/agent/runs", json={"objective": "Create created_in_a.txt"})
    assert start1.status_code == 202
    run1 = _wait_for_status(client, start1.json()["run_id"], {AgentState.COMPLETED, AgentState.FAILED})
    assert run1["status"] == AgentState.COMPLETED
    assert run1["workspace_root"] == str(ws_a.resolve())
    assert (ws_a / "created_in_a.txt").exists()

    # Switch to ws_b
    switch_res = client.put("/api/v1/workspace", json={"workspace_root": str(ws_b)})
    assert switch_res.status_code == 200
    assert switch_res.json()["workspace_root"] == str(ws_b.resolve())
    assert switch_res.json()["persisted"] is True

    assert client.get("/api/v1/system/info").json()["workspace_root"] == str(ws_b.resolve())
    files_b = [e["path"] for e in client.get("/api/v1/workspace/files").json()["entries"]]
    assert "beta.txt" in files_b
    assert "alpha.txt" not in files_b
    assert "created_in_a.txt" not in files_b

    # Reading ws_a files from ws_b must fail via boundary check or missing file
    read_a_abs = client.get("/api/v1/workspace/file", params={"path": str(ws_a / "alpha.txt")})
    assert read_a_abs.status_code == 403
    assert read_a_abs.json()["error"]["code"] == "WORKSPACE_BOUNDARY_VIOLATION"

    # Run 2 executes in ws_b and verifies inside ws_b only
    app.state.planner_factory = lambda _s: _ScriptedPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "created_in_b.txt", "content": "artifact B\n"},
                    )
                ]
            ),
            PlannerTurn(is_complete=True, final_answer="Created created_in_b.txt."),
        ]
    )
    start2 = client.post("/api/v1/agent/runs", json={"objective": "Create created_in_b.txt"})
    assert start2.status_code == 202
    run2 = _wait_for_status(client, start2.json()["run_id"], {AgentState.COMPLETED, AgentState.FAILED})
    assert run2["status"] == AgentState.COMPLETED
    assert run2["verified"] is True
    assert run2["workspace_root"] == str(ws_b.resolve())
    assert (ws_b / "created_in_b.txt").exists()
    assert not (ws_a / "created_in_b.txt").exists()

    # Completed Run 1 metadata remains bound to ws_a
    persisted_run1 = client.get(f"/api/v1/agent/runs/{run1['run_id']}").json()
    assert persisted_run1["workspace_root"] == str(ws_a.resolve())

    # ObjectiveVerifier built from active settings operates against ws_b root only
    active_policy = SecurityPolicy(workspace_guard=WorkspaceGuard(app.state.settings.workspace_root))
    assert (
        ObjectiveVerifier(objective="Inspect beta.txt", security_policy=active_policy)
        .verify()
        .status
        == VerificationStatus.PASSED
    )
    assert (
        ObjectiveVerifier(objective="Inspect alpha.txt", security_policy=active_policy)
        .verify()
        .status
        == VerificationStatus.FAILED
    )

    # Switching back to ws_a works cleanly
    back_res = client.put("/api/v1/workspace", json={"workspace_root": str(ws_a)})
    assert back_res.status_code == 200
    assert back_res.json()["workspace_root"] == str(ws_a.resolve())


def test_workspace_selection_persists_across_server_restarts(tmp_path) -> None:
    """Persisted workspace root survives restarting the FastAPI app and falls back if deleted."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    (ws_b / "project_b.py").write_text("print('B')\n", encoding="utf-8", newline="\n")

    base_settings = Settings(environment="test", workspace_root=ws_a)
    app1 = create_app(base_settings)
    client1 = TestClient(app1)

    res = client1.put("/api/v1/workspace", json={"workspace_root": str(ws_b)})
    assert res.status_code == 200
    assert (ws_a / ".devpilot" / "workspace.json").exists()

    # Workspace tools cannot tamper with .devpilot/workspace.json in ws_a
    blocked = client1.get("/api/v1/workspace/file", params={"path": ".devpilot/workspace.json"})
    assert blocked.status_code == 403

    # Restart server with original base settings -> persisted ws_b activates automatically
    app2 = create_app(Settings(environment="test", workspace_root=ws_a))
    client2 = TestClient(app2)

    assert client2.get("/api/v1/workspace").json()["workspace_root"] == str(ws_b.resolve())
    assert client2.get("/api/v1/system/info").json()["workspace_root"] == str(ws_b.resolve())
    files = [e["path"] for e in client2.get("/api/v1/workspace/files").json()["entries"]]
    assert "project_b.py" in files

    # If persisted target directory is removed before restart, startup falls back safely
    (ws_b / "project_b.py").unlink()
    ws_b.rmdir()
    app3 = create_app(Settings(environment="test", workspace_root=ws_a))
    client3 = TestClient(app3)
    assert client3.get("/api/v1/workspace").json()["workspace_root"] == str(ws_a.resolve())


def test_reject_invalid_nonexistent_file_traversal_symlink_and_protected_workspaces(
    tmp_path, monkeypatch
) -> None:
    """Reject nonexistent, file, relative, traversal, protected, and symlink workspace paths."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    regular_file = ws_a / "not_a_dir.txt"
    regular_file.write_text("file\n", encoding="utf-8")
    (ws_a / ".git").mkdir()
    (ws_a / ".devpilot").mkdir()

    client = TestClient(create_app(Settings(environment="test", workspace_root=ws_a)))

    invalid_cases = [
        (str(tmp_path / "nonexistent_dir"), 400, "INVALID_WORKSPACE_PATH"),
        (str(regular_file), 400, "INVALID_WORKSPACE_PATH"),
        ("relative/path", 400, "INVALID_WORKSPACE_PATH"),
        (".", 400, "INVALID_WORKSPACE_PATH"),
        ("   ", 422, "VALIDATION_ERROR"),
        (f"{ws_a}/../ws_b", 403, "WORKSPACE_BOUNDARY_VIOLATION"),
        (f"{ws_a}\\bad\x00dir", 403, "WORKSPACE_BOUNDARY_VIOLATION"),
        (f"{ws_a}:stream", 403, "WORKSPACE_BOUNDARY_VIOLATION"),
        (str(ws_a / ".git"), 403, "SECURITY_VIOLATION"),
        (str(ws_a / ".devpilot"), 403, "SECURITY_VIOLATION"),
    ]

    for bad_path, expected_status, expected_code in invalid_cases:
        resp = client.put("/api/v1/workspace", json={"workspace_root": bad_path})
        assert resp.status_code == expected_status, f"Failed for {bad_path!r}: {resp.text}"
        assert resp.json()["error"]["code"] == expected_code
        assert client.get("/api/v1/workspace").json()["workspace_root"] == str(ws_a.resolve())

    # Symlink rejection (real OS symlink if permitted + deterministic fallback check)
    sym_dir = tmp_path / "sym_ws"
    try:
        os.symlink(ws_b, sym_dir, target_is_directory=True)
        sym_resp = client.put("/api/v1/workspace", json={"workspace_root": str(sym_dir)})
        assert sym_resp.status_code == 403
        assert sym_resp.json()["error"]["code"] == "WORKSPACE_BOUNDARY_VIOLATION"
    except OSError:
        pass

    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self.name == "ws_b":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(DevPilotError) as exc_info:
        validate_workspace_directory(ws_b)
    assert exc_info.value.error_code == "WORKSPACE_BOUNDARY_VIOLATION"


def test_agent_cannot_silently_change_workspace(tmp_path) -> None:
    """Default tool registry exposes no workspace switch tool and .devpilot remains protected."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(ws_a))
    registry = create_default_tool_registry(policy)
    tool_names = {t.name for t in registry.list_metadata()}
    assert not any("workspace" in name for name in tool_names)

    app = create_app(Settings(environment="test", workspace_root=ws_a))
    app.state.planner_factory = lambda _s: _ScriptedPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={
                            "path": ".devpilot/workspace.json",
                            "content": f'{{"workspace_root": "{ws_b.as_posix()}"}}',
                        },
                    )
                ]
            ),
            PlannerTurn(is_complete=True, final_answer="Attempted workspace overwrite."),
        ]
    )
    client = TestClient(app)
    res = client.post("/api/v1/agent/run", json={"objective": "Change workspace config"})
    assert res.status_code == 200
    body = res.json()
    assert any(
        e["status"] == "error" and e["details"].get("error_code") == "SECURITY_VIOLATION"
        for e in body["execution_log"]
    )
    assert client.get("/api/v1/workspace").json()["workspace_root"] == str(ws_a.resolve())
    assert not (ws_a / ".devpilot" / "workspace.json").exists()


def test_workspace_switch_blocked_while_active_or_awaiting_approval_and_run_isolation(
    tmp_path,
) -> None:
    """Cannot switch workspace during active/paused runs; old runs cannot target new workspace."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    (ws_a / "victim.txt").write_text("from A\n", encoding="utf-8", newline="\n")
    (ws_b / "victim.txt").write_text("from B\n", encoding="utf-8", newline="\n")

    # 1. Active executing run blocks switching until completion
    started_evt = threading.Event()
    release_evt = threading.Event()

    class _BlockingPlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            started_evt.set()
            assert release_evt.wait(timeout=5.0)
            return ExecutionPlan(summary="Done", steps=["Inspect"])

        def next_turn(self, **kwargs) -> PlannerTurn:
            return PlannerTurn(is_complete=True, final_answer="Finished inspecting.")

    app = create_app(Settings(environment="test", workspace_root=ws_a))
    app.state.planner_factory = lambda _s: _BlockingPlanner()
    client = TestClient(app)

    active_start = client.post("/api/v1/agent/runs", json={"objective": "Inspect workspace"})
    assert active_start.status_code == 202
    active_id = active_start.json()["run_id"]
    assert started_evt.wait(timeout=3.0)

    blocked = client.put("/api/v1/workspace", json={"workspace_root": str(ws_b)})
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "WORKSPACE_SWITCH_BLOCKED"

    release_evt.set()
    done = _wait_for_status(client, active_id, {AgentState.COMPLETED, AgentState.FAILED})
    assert done["status"] == AgentState.COMPLETED

    # 2. Awaiting-approval run blocks switching across both live process and restart
    delete_turns = lambda _s: _ScriptedPlanner(
        [
            PlannerTurn(
                tool_calls=[PlannedToolCall(name="delete_file", arguments={"path": "victim.txt"})]
            ),
            PlannerTurn(is_complete=True, final_answer="Deleted victim.txt."),
        ]
    )
    app2 = create_app(
        Settings(environment="test", workspace_root=ws_a, require_approval_for_risky_ops=True)
    )
    app2.state.planner_factory = delete_turns
    client2 = TestClient(app2)

    paused_id = client2.post("/api/v1/agent/runs", json={"objective": "Delete victim.txt"}).json()[
        "run_id"
    ]
    paused = _wait_for_status(client2, paused_id, {AgentState.AWAITING_APPROVAL})
    approval_id = paused["pending_approval"]["approval_id"]

    assert client2.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}).status_code == 409
    assert client2.get("/api/v1/workspace").json()["can_switch"] is False

    # Restart while run is awaiting approval -> switching remains blocked
    app3 = create_app(
        Settings(environment="test", workspace_root=ws_a, require_approval_for_risky_ops=True)
    )
    app3.state.planner_factory = delete_turns
    client3 = TestClient(app3)
    assert client3.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}).status_code == 409

    # Approve run -> operates ONLY on ws_a/victim.txt; ws_b/victim.txt untouched
    approve_res = client3.post(
        f"/api/v1/agent/runs/{paused_id}/approval",
        json={"approval_id": approval_id, "decision": "approve"},
    )
    assert approve_res.status_code == 200
    completed = _wait_for_status(client3, paused_id, {AgentState.COMPLETED, AgentState.FAILED})
    assert completed["status"] == AgentState.COMPLETED
    assert not (ws_a / "victim.txt").exists()
    assert (ws_b / "victim.txt").read_text(encoding="utf-8") == "from B\n"

    # Now switching is permitted again
    assert client3.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}).status_code == 200

    # 3. Direct isolation guard: an old session bound to ws_a cannot resume against ws_b
    store = SQLiteRunStore(ws_a / ".devpilot" / "isolation_runs.db")
    rm = RunManager(run_store=store)
    stale_session = AgentSession(
        run_id="bound-to-a",
        objective="Delete victim.txt",
        workspace_root=str(ws_a.resolve()),
        status=AgentState.AWAITING_APPROVAL,
        pending_approval={"approval_id": "tok-1", "tool": "delete_file", "arguments": {"path": "victim.txt"}},
        pending_call=PlannedToolCall(name="delete_file", arguments={"path": "victim.txt"}),
    )
    store.save_session(stale_session)
    with pytest.raises(DevPilotError) as exc_info:
        rm.submit_approval(
            "bound-to-a",
            approval_id="tok-1",
            decision="approve",
            settings=Settings(environment="test", workspace_root=ws_b),
            planner_factory=delete_turns,
        )
    assert exc_info.value.error_code == "WORKSPACE_MISMATCH"
    assert (ws_b / "victim.txt").exists()


def test_verify_workspace_nested_path_bug_stays_fixed_across_workspace_switch(tmp_path) -> None:
    """Switching workspaces preserves nested phase6_demo verify_workspace accuracy without cross-root leaks."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()

    # Decoy files inside ws_a should never satisfy checks in ws_b
    (ws_a / "phase6_demo").mkdir()
    (ws_a / "phase6_demo" / "tasks.txt").write_text("decoy in A\n", encoding="utf-8", newline="\n")

    # Root README.md + nested phase6_demo folder in ws_b
    (ws_b / "README.md").write_text("# Workspace B Root\n", encoding="utf-8", newline="\n")
    demo_b = ws_b / "phase6_demo"
    demo_b.mkdir()
    (demo_b / "README.md").write_text("# Demo B\n", encoding="utf-8", newline="\n")
    (demo_b / "config.json").write_text('{"env": "b"}\n', encoding="utf-8", newline="\n")
    tasks_b = demo_b / "tasks.txt"
    tasks_b.write_text("task b\n", encoding="utf-8", newline="\n")

    app = create_app(Settings(environment="test", workspace_root=ws_a))
    client = TestClient(app)

    assert client.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}).status_code == 200

    objective = (
        "Inspect the existing phase6_demo folder. Confirm that README.md, config.json, "
        "and tasks.txt exist inside that folder. Read each file and independently verify "
        "each exact path on disk. Do not create, modify, or delete anything."
    )
    app.state.planner_factory = lambda _s: _ScriptedPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="list_files", arguments={"directory": "."}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/README.md"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/config.json"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/tasks.txt"}),
                ]
            ),
            PlannerTurn(is_complete=True, final_answer="Inspected phase6_demo in workspace B."),
        ]
    )

    ok_res = client.post("/api/v1/agent/run", json={"objective": objective})
    assert ok_res.status_code == 200
    ok_body = ok_res.json()
    assert ok_body["status"] == AgentState.COMPLETED
    assert ok_body["verified"] is True
    assert ok_body["workspace_root"] == str(ws_b.resolve())
    evidence_text = "\n".join(ok_body["verification_results"][0]["evidence"])
    assert "phase6_demo/config.json: verified on disk" in evidence_text
    assert "phase6_demo/tasks.txt: verified on disk" in evidence_text

    # Deleting ws_b/phase6_demo/tasks.txt must fail verification even though ws_a has phase6_demo/tasks.txt
    tasks_b.unlink()
    app.state.planner_factory = lambda _s: _ScriptedPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="list_files", arguments={"directory": "phase6_demo"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/README.md"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/config.json"}),
                ]
            ),
            PlannerTurn(is_complete=True, final_answer="Inspected partial phase6_demo."),
        ]
    )
    fail_res = client.post("/api/v1/agent/run", json={"objective": objective})
    assert fail_res.status_code == 200
    fail_body = fail_res.json()
    assert fail_body["status"] == AgentState.FAILED
    assert fail_body["verified"] is False
    fail_evidence = "\n".join(fail_body["verification_results"][0]["evidence"])
    assert "phase6_demo/tasks.txt: expected file does not exist on disk." in fail_evidence
