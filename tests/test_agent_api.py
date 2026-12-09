"""API endpoint tests for POST /api/v1/agent/run."""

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


class _ApiMockPlanner(AgentPlanner):
    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(summary="Create file", steps=["Create hello.txt"])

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
                        arguments={"path": "hello.txt", "content": "Hello DevPilot\n"},
                    )
                ]
            )
        return PlannerTurn(is_complete=True, final_answer="Created hello.txt.")


def test_agent_run_endpoint_executes_within_workspace(tmp_path) -> None:
    """POST /api/v1/agent/run executes multi-step agent loop and returns audit trail."""
    settings = Settings(environment="test", workspace_root=tmp_path)
    app = create_app(settings)
    app.state.planner_factory = lambda _settings: _ApiMockPlanner()
    client = TestClient(app)

    response = client.post(
        "/api/v1/agent/run",
        json={"objective": "Create hello.txt with a greeting"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == AgentState.COMPLETED
    assert body["modified_files"] == ["hello.txt"]
    assert body["steps_executed"] == 2
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "Hello DevPilot\n"


def test_agent_run_endpoint_returns_configuration_error_without_gemini_key(tmp_path) -> None:
    """POST /api/v1/agent/run returns structured CONFIGURATION_ERROR when key is unset."""
    settings = Settings(environment="test", workspace_root=tmp_path, gemini_api_key=None)
    app = create_app(settings)
    client = TestClient(app)

    response = client.post("/api/v1/agent/run", json={"objective": "Inspect project"})

    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "CONFIGURATION_ERROR"


def test_agent_run_endpoint_validates_empty_objective(tmp_path) -> None:
    """Blank or whitespace-only objective payloads return structured 422 VALIDATION_ERROR."""
    settings = Settings(environment="test", workspace_root=tmp_path)
    app = create_app(settings)
    client = TestClient(app)

    for blank in ("", "   "):
        response = client.post("/api/v1/agent/run", json={"objective": blank})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"
