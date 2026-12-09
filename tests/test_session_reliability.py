"""Phase 4 session reliability tests: concurrency, state transitions, and isolation."""

import time

from fastapi.testclient import TestClient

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
from app.tools import ToolMetadata


class _ConcurrentCreatePlanner(AgentPlanner):
    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary=f"Create for {objective}", steps=["Create file"])

    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        if len(history) == 1:
            time.sleep(0.02)
            filename = f"file_{objective.split()[-1]}.txt"
            return PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": filename, "content": f"content:{objective}\n"},
                    )
                ]
            )
        return PlannerTurn(is_complete=True, final_answer=f"Completed {objective}")


class _MultiCallApprovalPlanner(AgentPlanner):
    """Emits a HIGH-risk delete followed in the same turn by a create_file."""

    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary="Delete and create", steps=["Delete old", "Create new"])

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
                    PlannedToolCall(name="delete_file", arguments={"path": "old.txt"}),
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "replacement.txt", "content": "fresh\n"},
                    ),
                ]
            )
        return PlannerTurn(is_complete=True, final_answer="Replaced old.txt.")


def _wait_for_states(client: TestClient, run_id: str, target_states: set[str], timeout_s: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/agent/runs/{run_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in target_states:
            return body
        time.sleep(0.02)
    raise AssertionError(f"Run {run_id} did not reach {target_states}")


def test_concurrent_agent_runs_remain_isolated(tmp_path) -> None:
    """Multiple concurrent runs finish independently without cross-contaminating logs or files."""
    app = create_app(Settings(environment="test", workspace_root=tmp_path))
    app.state.planner_factory = lambda _settings: _ConcurrentCreatePlanner()
    client = TestClient(app)

    run_ids = []
    for idx in range(5):
        res = client.post("/api/v1/agent/runs", json={"objective": f"Create item {idx}"})
        assert res.status_code == 202
        run_ids.append((idx, res.json()["run_id"]))

    for idx, run_id in run_ids:
        final = _wait_for_states(client, run_id, {AgentState.COMPLETED, AgentState.FAILED})
        assert final["status"] == AgentState.COMPLETED
        assert final["verified"] is True
        expected_file = f"file_{idx}.txt"
        assert final["modified_files"] == [expected_file]
        assert (tmp_path / expected_file).read_text(encoding="utf-8") == f"content:Create item {idx}\n"


def test_cross_session_approval_isolation(tmp_path) -> None:
    """Approval token from Run B cannot approve or alter Run A."""
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")

    class _TargetDeletePlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(summary=objective, steps=[objective])

        def next_turn(
            self,
            *,
            objective: str,
            plan: ExecutionPlan,
            history: list[ConversationMessage],
            tools: list[ToolMetadata],
        ) -> PlannerTurn:
            if len(history) == 1:
                target = "a.txt" if "a.txt" in objective else "b.txt"
                return PlannerTurn(
                    tool_calls=[PlannedToolCall(name="delete_file", arguments={"path": target})]
                )
            return PlannerTurn(is_complete=True, final_answer="Deleted.")

    app = create_app(Settings(environment="test", workspace_root=tmp_path, require_approval_for_risky_ops=True))
    app.state.planner_factory = lambda _settings: _TargetDeletePlanner()
    client = TestClient(app)

    run_a = client.post("/api/v1/agent/runs", json={"objective": "Delete a.txt"}).json()["run_id"]
    run_b = client.post("/api/v1/agent/runs", json={"objective": "Delete b.txt"}).json()["run_id"]

    paused_a = _wait_for_states(client, run_a, {AgentState.AWAITING_APPROVAL})
    paused_b = _wait_for_states(client, run_b, {AgentState.AWAITING_APPROVAL})

    approval_a = paused_a["pending_approval"]["approval_id"]
    approval_b = paused_b["pending_approval"]["approval_id"]
    assert approval_a != approval_b

    # Submitting Run B's approval_id to Run A must fail cleanly
    cross = client.post(
        f"/api/v1/agent/runs/{run_a}/approval",
        json={"approval_id": approval_b, "decision": "approve"},
    )
    assert cross.status_code == 409
    assert cross.json()["error"]["code"] == "APPROVAL_MISMATCH"
    assert (tmp_path / "a.txt").exists()
    assert (tmp_path / "b.txt").exists()


def test_invalid_run_ids_and_invalid_state_transitions(tmp_path) -> None:
    """Invalid run IDs return 404 and approving a completed run returns 409."""
    app = create_app(Settings(environment="test", workspace_root=tmp_path))
    app.state.planner_factory = lambda _settings: _ConcurrentCreatePlanner()
    client = TestClient(app)

    # Unknown run_id on approval endpoint
    missing = client.post(
        "/api/v1/agent/runs/nonexistent/approval",
        json={"approval_id": "abc", "decision": "approve"},
    )
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "RUN_NOT_FOUND"

    # Completed run cannot accept approval
    run_id = client.post("/api/v1/agent/runs", json={"objective": "Create item 99"}).json()[
        "run_id"
    ]
    completed = _wait_for_states(client, run_id, {AgentState.COMPLETED, AgentState.FAILED})
    assert completed["status"] == AgentState.COMPLETED

    invalid_transition = client.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": "any-id", "decision": "approve"},
    )
    assert invalid_transition.status_code == 409
    assert invalid_transition.json()["error"]["code"] == "INVALID_RUN_STATE"


def test_approval_continuation_executes_remaining_calls_in_paused_turn(tmp_path) -> None:
    """Resuming after approval runs remaining tool calls in the same turn and verifies disk state."""
    (tmp_path / "old.txt").write_text("old", encoding="utf-8")

    app = create_app(Settings(environment="test", workspace_root=tmp_path, require_approval_for_risky_ops=True))
    app.state.planner_factory = lambda _settings: _MultiCallApprovalPlanner()
    client = TestClient(app)

    run_id = client.post("/api/v1/agent/runs", json={"objective": "Replace old.txt"}).json()[
        "run_id"
    ]
    paused = _wait_for_states(client, run_id, {AgentState.AWAITING_APPROVAL})
    assert (tmp_path / "old.txt").exists()
    assert not (tmp_path / "replacement.txt").exists()

    approval_id = paused["pending_approval"]["approval_id"]
    client.post(
        f"/api/v1/agent/runs/{run_id}/approval",
        json={"approval_id": approval_id, "decision": "approve"},
    )

    completed = _wait_for_states(client, run_id, {AgentState.COMPLETED, AgentState.FAILED})
    assert completed["status"] == AgentState.COMPLETED
    assert completed["verified"] is True
    assert not (tmp_path / "old.txt").exists()
    assert (tmp_path / "replacement.txt").read_text(encoding="utf-8") == "fresh\n"
