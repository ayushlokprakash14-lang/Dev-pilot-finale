"""Phase 5 tests: SQLite run persistence, interrupted runs, budgets, recovery, and security."""

import concurrent.futures
import sqlite3
import time

from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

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
from app.agent.llm import PlannerError
from app.config import Settings
from app.main import create_app
from app.models.errors import SecurityViolationError
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import ToolMetadata, create_default_tool_registry


class _CreateFilePlanner(AgentPlanner):
    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary="Create persisted artifact", steps=["Create file"])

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
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "persisted.txt", "content": "saved across restarts\n"},
                    )
                ]
            )
        return PlannerTurn(is_complete=True, final_answer="Created persisted.txt.")


class _HighRiskDeletePlanner(AgentPlanner):
    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary="Delete target", steps=["Delete target.txt"])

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
                tool_calls=[PlannedToolCall(name="delete_file", arguments={"path": "target.txt"})]
            )
        return PlannerTurn(is_complete=True, final_answer="Deleted target.txt.")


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


def test_run_persistence_across_backend_restarts(tmp_path) -> None:
    """Completed runs and metadata survive backend restarts via SQLiteRunStore."""
    settings = Settings(environment="test", workspace_root=tmp_path)
    app1 = create_app(settings)
    app1.state.planner_factory = lambda _s: _CreateFilePlanner()
    client1 = TestClient(app1)

    start = client1.post("/api/v1/agent/runs", json={"objective": "Create persisted.txt"})
    assert start.status_code == 202
    run_id = start.json()["run_id"]
    completed = _wait_for_status(client1, run_id, {AgentState.COMPLETED, AgentState.FAILED})
    assert completed["status"] == AgentState.COMPLETED
    assert completed["remaining_steps"] == settings.max_agent_steps - completed["steps_executed"]

    # Simulate full backend restart: brand-new FastAPI app pointing to the same SQLite DB
    app2 = create_app(settings)
    client2 = TestClient(app2)

    recovered = client2.get(f"/api/v1/agent/runs/{run_id}")
    assert recovered.status_code == 200
    body = recovered.json()
    assert body["run_id"] == run_id
    assert body["status"] == AgentState.COMPLETED
    assert body["verified"] is True
    assert body["modified_files"] == ["persisted.txt"]

    history = client2.get("/api/v1/agent/runs")
    assert history.status_code == 200
    assert any(item["run_id"] == run_id for item in history.json())


def test_interrupted_runs_marked_and_cannot_be_resumed_unsafely(tmp_path) -> None:
    """Active runs left in SQLite when backend restarts become INTERRUPTED and stay terminal."""
    db_path = tmp_path / ".devpilot" / "runs.db"
    store1 = SQLiteRunStore(db_path)

    active_session = AgentSession(
        run_id="active-crash-run",
        objective="Modify files mid-flight",
        status=AgentState.EXECUTING,
        steps_executed=3,
        max_steps=30,
        max_retries=3,
        max_consecutive_planning_failures=2,
    )
    done_session = AgentSession(
        run_id="finished-run",
        objective="Already completed",
        status=AgentState.COMPLETED,
        verified=True,
        steps_executed=2,
        max_steps=30,
        max_retries=3,
        max_consecutive_planning_failures=2,
    )
    store1.save_session(active_session)
    store1.save_session(done_session)

    # Restart backend app
    settings = Settings(environment="test", workspace_root=tmp_path, run_db_path=db_path)
    app2 = create_app(settings)
    client2 = TestClient(app2)

    interrupted = client2.get("/api/v1/agent/runs/active-crash-run")
    assert interrupted.status_code == 200
    interrupted_body = interrupted.json()
    assert interrupted_body["status"] == AgentState.INTERRUPTED
    assert "interrupted" in interrupted_body["error"].lower()
    assert any(e["action"] == "process_restart" for e in interrupted_body["execution_log"])

    finished = client2.get("/api/v1/agent/runs/finished-run")
    assert finished.status_code == 200
    assert finished.json()["status"] == AgentState.COMPLETED

    # Cannot resume an interrupted run via approval endpoint
    attempt = client2.post(
        "/api/v1/agent/runs/active-crash-run/approval",
        json={"approval_id": "forged", "decision": "approve"},
    )
    assert attempt.status_code == 409
    assert attempt.json()["error"]["code"] == "INVALID_RUN_STATE"


def test_approval_integrity_preserved_across_backend_restart(tmp_path) -> None:
    """AWAITING_APPROVAL run survives restart, enforces single-use approval, and executes safely."""
    target = tmp_path / "target.txt"
    target.write_text("sensitive", encoding="utf-8")
    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        require_approval_for_risky_ops=True,
    )

    # Instance 1 pauses at approval gate
    app1 = create_app(settings)
    app1.state.planner_factory = lambda _s: _HighRiskDeletePlanner()
    client1 = TestClient(app1)

    run_id = client1.post("/api/v1/agent/runs", json={"objective": "Delete target.txt"}).json()[
        "run_id"
    ]
    paused = _wait_for_status(client1, run_id, {AgentState.AWAITING_APPROVAL})
    approval_id = paused["pending_approval"]["approval_id"]
    assert target.exists()

    # Instance 2 starts after restart using the same SQLite DB
    app2 = create_app(settings)
    app2.state.planner_factory = lambda _s: _HighRiskDeletePlanner()
    client2 = TestClient(app2)

    recovered = client2.get(f"/api/v1/agent/runs/{run_id}").json()
    assert recovered["status"] == AgentState.AWAITING_APPROVAL
    assert recovered["pending_approval"]["approval_id"] == approval_id

    # Wrong token fails after restart
    bad = client2.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": "tampered", "decision": "approve"},
    )
    assert bad.status_code == 409
    assert target.exists()

    # Valid token resumes and deletes file
    ok = client2.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": approval_id, "decision": "approve"},
    )
    assert ok.status_code == 200
    completed = _wait_for_status(client2, run_id, {AgentState.COMPLETED, AgentState.FAILED})
    assert completed["status"] == AgentState.COMPLETED
    assert completed["verified"] is True
    assert not target.exists()

    # Replaying approval token even after a third restart must fail
    app3 = create_app(settings)
    client3 = TestClient(app3)
    replay = client3.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": approval_id, "decision": "approve"},
    )
    assert replay.status_code == 409
    assert replay.json()["error"]["code"] == "APPROVAL_ALREADY_USED"


def test_concurrent_status_retrieval_is_thread_safe(tmp_path) -> None:
    """Concurrent writes from workers and parallel GET status reads never conflict or fail."""
    class _SlowPlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(summary=objective, steps=["Create output"])

        def next_turn(
            self,
            *,
            objective: str,
            plan: ExecutionPlan,
            history: list[ConversationMessage],
            tools: list[ToolMetadata],
        ) -> PlannerTurn:
            if len(history) == 1:
                time.sleep(0.03)
                suffix = objective.split()[-1]
                return PlannerTurn(
                    tool_calls=[
                        PlannedToolCall(
                            name="create_file",
                            arguments={"path": f"out_{suffix}.txt", "content": suffix},
                        )
                    ]
                )
            return PlannerTurn(is_complete=True, final_answer="Done.")

    settings = Settings(environment="test", workspace_root=tmp_path)
    app = create_app(settings)
    app.state.planner_factory = lambda _s: _SlowPlanner()
    manager: RunManager = app.state.run_manager

    run_ids = [
        manager.start_run(f"Task {i}", settings=settings, planner_factory=app.state.planner_factory).run_id
        for i in range(4)
    ]

    def _poll_reader(rid: str) -> str:
        for _ in range(100):
            snap = manager.get_run(rid)
            _ = manager.list_runs()
            if snap.status in {AgentState.COMPLETED, AgentState.FAILED}:
                return snap.status.value
            time.sleep(0.01)
        return "timeout"

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_poll_reader, rid) for rid in run_ids for _ in range(2)]
        statuses = [f.result() for f in futures]

    assert all(s == AgentState.COMPLETED.value for s in statuses)


def test_duplicate_operation_prevention_blocks_repeated_mutation(tmp_path) -> None:
    """Identical mutating tool calls repeated in the same run are prevented from re-executing."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=6, max_retries=3)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    class _DuplicatePlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(summary="Create once", steps=["Create dup.txt"])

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
                        PlannedToolCall(
                            name="create_file",
                            arguments={"path": "dup.txt", "content": "v1", "overwrite": True},
                        )
                    ]
                )
            if len(history) == 3:
                # Duplicate identical overwrite call -> must be prevented without touching disk again
                return PlannerTurn(
                    tool_calls=[
                        PlannedToolCall(
                            name="create_file",
                            arguments={"path": "dup.txt", "content": "v1", "overwrite": True},
                        )
                    ]
                )
            return PlannerTurn(is_complete=True, final_answer="Finished.")

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=_DuplicatePlanner(),
    ).run("Create dup.txt")

    assert result.status == AgentState.COMPLETED
    assert any(
        e.status == "skipped_duplicate"
        and e.details.get("error_code") == "DUPLICATE_OPERATION_PREVENTED"
        for e in result.execution_log
    )


def test_configurable_execution_limits_and_consecutive_planning_failures(tmp_path) -> None:
    """Settings enforce upper bounds, expose limits via /system/info, and stop on planning limit."""
    with pytest.raises(ValidationError):
        Settings(workspace_root=tmp_path, max_consecutive_planning_failures=0)
    with pytest.raises(ValidationError):
        Settings(workspace_root=tmp_path, max_consecutive_planning_failures=11)

    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        max_agent_steps=25,
        max_retries=5,
        max_consecutive_planning_failures=2,
    )
    app = create_app(settings)
    client = TestClient(app)

    info = client.get("/api/v1/system/info").json()
    assert info["max_agent_steps"] == 25
    assert info["max_retries"] == 5
    assert info["max_consecutive_planning_failures"] == 2

    # 2 consecutive transient planning failures must halt before consuming all 5 max_retries
    class _FailingPlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            raise PlannerError("Temporary upstream error", retryable=True)

        def next_turn(self, **kwargs) -> PlannerTurn:
            raise AssertionError("Should not reach next_turn")

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    result = AgentOrchestrator(
        settings=settings,
        tool_registry=create_default_tool_registry(policy),
        security_policy=policy,
        planner=_FailingPlanner(),
    ).run("Plan task")

    assert result.status == AgentState.FAILED
    assert result.retries_used == 1
    assert result.planning_failures == 2
    assert "consecutive planning failures" in (result.error or "").lower()


def test_run_db_is_protected_from_workspace_tools_and_contains_no_secrets(tmp_path) -> None:
    """Workspace tools cannot access .devpilot/runs.db and SQLite stores no raw API keys."""
    secret = "AIzaPersistedSecretNeverStored12345"
    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        gemini_api_key=secret,
    )
    app = create_app(settings)
    app.state.planner_factory = lambda _s: _CreateFilePlanner()
    client = TestClient(app)

    run_id = client.post("/api/v1/agent/runs", json={"objective": f"Create file {secret}"}).json()[
        "run_id"
    ]
    _wait_for_status(client, run_id, {AgentState.COMPLETED, AgentState.FAILED})

    # Workspace API/tools must block reading .devpilot/runs.db
    db_read = client.get("/api/v1/workspace/file", params={"path": ".devpilot/runs.db"})
    assert db_read.status_code == 403
    assert db_read.json()["error"]["code"] == "SECURITY_VIOLATION"

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    with pytest.raises(SecurityViolationError):
        policy.validate_workspace_path(".devpilot/runs.db")

    # Verify SQLite file contents do not contain raw secret
    conn = sqlite3.connect(str(settings.resolved_run_db_path))
    rows = conn.execute("SELECT objective, execution_log_json, error FROM runs").fetchall()
    conn.close()
    assert secret not in str(rows)
