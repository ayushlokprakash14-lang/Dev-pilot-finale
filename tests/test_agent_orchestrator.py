"""Tests for AgentOrchestrator multi-step execution, limits, recovery, and security."""

from typing import Any

from pydantic import BaseModel, Field

from app.agent import (
    AgentOrchestrator,
    AgentPlanner,
    AgentState,
    ConversationMessage,
    ExecutionPlan,
    PlannedToolCall,
    PlannerTurn,
)
from app.agent.llm import PlannerError
from app.config import Settings
from app.security import RiskLevel, SecurityPolicy, WorkspaceGuard
from app.tools import BaseTool, ToolMetadata, create_default_tool_registry


class _ScriptedPlanner(AgentPlanner):
    """Deterministic scripted planner for testing orchestrator loops."""

    def __init__(self, plan: ExecutionPlan, turns: list[PlannerTurn | Exception]) -> None:
        self._plan = plan
        self._turns = list(turns)
        self.recorded_histories: list[list[ConversationMessage]] = []

    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return self._plan

    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        self.recorded_histories.append(list(history))
        item = self._turns.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _RiskyArgs(BaseModel):
    action: str = Field(min_length=1)


class _RiskyTool(BaseTool):
    name = "deploy_preview"
    description = "Simulated high-risk action requiring approval."
    risk_level = RiskLevel.HIGH
    input_schema = _RiskyArgs

    def execute(self, args: BaseModel) -> dict[str, Any]:
        return {"deployed": _RiskyArgs.model_validate(args).action}


def test_orchestrator_multi_step_inspect_edit_and_create(tmp_path) -> None:
    """Orchestrator inspects workspace, edits an existing file, creates a file, and logs steps."""
    (tmp_path / "README.md").write_text("# Old Title\n", encoding="utf-8")

    settings = Settings(workspace_root=tmp_path, max_agent_steps=10, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedPlanner(
        plan=ExecutionPlan(
            summary="Inspect workspace, update README, and add notes.",
            steps=["List files", "Read README.md", "Edit README.md", "Create NOTES.md"],
        ),
        turns=[
            PlannerTurn(
                tool_calls=[PlannedToolCall(name="list_files", arguments={"directory": "."})]
            ),
            PlannerTurn(
                tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "README.md"})]
            ),
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="edit_file",
                        arguments={
                            "path": "README.md",
                            "target": "# Old Title",
                            "replacement": "# DevPilot Project",
                        },
                    ),
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "NOTES.md", "content": "Updated title.\n"},
                    ),
                ]
            ),
            PlannerTurn(
                is_complete=True,
                final_answer="Updated README.md and created NOTES.md.",
            ),
        ],
    )

    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    )
    result = orchestrator.run("Rename title in README and add NOTES.md")

    assert result.status == AgentState.COMPLETED
    assert result.steps_executed == 4
    assert result.retries_used == 0
    assert result.modified_files == ["README.md", "NOTES.md"]
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "# DevPilot Project\n"
    assert (tmp_path / "NOTES.md").read_text(encoding="utf-8") == "Updated title.\n"
    assert any(e.state == AgentState.PLANNING and e.status == "succeeded" for e in result.execution_log)
    assert any(e.action == "tool:edit_file" and e.status == "succeeded" for e in result.execution_log)
    assert result.execution_log[-1].state == AgentState.COMPLETED


def test_orchestrator_recovers_from_tool_and_boundary_errors(tmp_path) -> None:
    """Orchestrator feeds recoverable tool/security failures back so the agent can self-correct."""
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    settings = Settings(workspace_root=tmp_path, max_agent_steps=6, max_retries=3)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedPlanner(
        plan=ExecutionPlan(summary="Update VALUE safely", steps=["Edit app.py"]),
        turns=[
            # First attempt violates workspace boundary -> caught & returned as ToolObservation error
            PlannerTurn(
                tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "../escape.txt"})]
            ),
            # Second attempt recovers with valid workspace path
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="edit_file",
                        arguments={"path": "app.py", "target": "VALUE = 1", "replacement": "VALUE = 2"},
                    )
                ]
            ),
            PlannerTurn(is_complete=True, final_answer="Recovered and updated app.py."),
        ],
    )

    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    )
    result = orchestrator.run("Update VALUE in app.py")

    assert result.status == AgentState.COMPLETED
    assert result.retries_used == 1
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    # Verify the error observation was fed back to the planner on step 2
    second_turn_history = planner.recorded_histories[1]
    tool_msg = second_turn_history[-1]
    assert tool_msg.role == "tool"
    assert tool_msg.tool_results[0].success is False
    assert tool_msg.tool_results[0].error_code == "WORKSPACE_BOUNDARY_VIOLATION"


def test_orchestrator_enforces_max_steps_limit(tmp_path) -> None:
    """Orchestrator stops safely when max_agent_steps is reached."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=2, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedPlanner(
        plan=ExecutionPlan(summary="Loop", steps=["List forever"]),
        turns=[
            PlannerTurn(tool_calls=[PlannedToolCall(name="list_files", arguments={})]),
            PlannerTurn(tool_calls=[PlannedToolCall(name="list_files", arguments={})]),
            PlannerTurn(is_complete=True, final_answer="Should not reach step 3"),
        ],
    )

    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    )
    result = orchestrator.run("Keep listing")

    assert result.status == AgentState.FAILED
    assert result.steps_executed == 2
    assert "maximum agent step limit" in (result.error or "").lower()


def test_orchestrator_enforces_retry_limit_on_repeated_errors(tmp_path) -> None:
    """Orchestrator fails cleanly once max_retries is exceeded."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=10, max_retries=1)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedPlanner(
        plan=ExecutionPlan(summary="Read missing files", steps=["Read missing"]),
        turns=[
            PlannerTurn(tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "a.txt"})]),
            PlannerTurn(tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "b.txt"})]),
        ],
    )

    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    )
    result = orchestrator.run("Read missing files")

    assert result.status == AgentState.FAILED
    assert result.retries_used == 2
    assert "exceeded maximum retries" in (result.error or "").lower()


def test_orchestrator_retries_transient_planner_errors(tmp_path) -> None:
    """Orchestrator retries transient PlannerError up to max_retries."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=5, max_retries=1)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedPlanner(
        plan=ExecutionPlan(summary="Handle transient LLM error", steps=["Respond"]),
        turns=[
            PlannerError("Temporary upstream timeout"),
            PlannerTurn(is_complete=True, final_answer="Succeeded after retry."),
        ],
    )

    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    )
    result = orchestrator.run("Complete task")

    assert result.status == AgentState.COMPLETED
    assert result.retries_used == 1
    assert any(e.status == "retrying" for e in result.execution_log)


def test_orchestrator_pauses_or_approves_high_risk_tool(tmp_path) -> None:
    """High-risk tools pause in AWAITING_APPROVAL unless approved by approval_handler."""
    settings = Settings(
        workspace_root=tmp_path,
        max_agent_steps=5,
        require_approval_for_risky_ops=True,
    )
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path), require_approval_for_risky_ops=True)
    registry = create_default_tool_registry(policy)
    registry.register(_RiskyTool())

    planner_paused = _ScriptedPlanner(
        plan=ExecutionPlan(summary="Deploy", steps=["Run deploy_preview"]),
        turns=[PlannerTurn(tool_calls=[PlannedToolCall(name="deploy_preview", arguments={"action": "stage"})])],
    )
    paused = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner_paused,
    ).run("Deploy preview")

    assert paused.status == AgentState.AWAITING_APPROVAL
    assert paused.pending_approval is not None
    assert paused.pending_approval["tool"] == "deploy_preview"

    planner_approved = _ScriptedPlanner(
        plan=ExecutionPlan(summary="Deploy", steps=["Run deploy_preview"]),
        turns=[
            PlannerTurn(tool_calls=[PlannedToolCall(name="deploy_preview", arguments={"action": "stage"})]),
            PlannerTurn(is_complete=True, final_answer="Deployed."),
        ],
    )
    approved = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner_approved,
        approval_handler=lambda tool_name, args: tool_name == "deploy_preview",
    ).run("Deploy preview")

    assert approved.status == AgentState.COMPLETED
    assert any(e.action == "approval:deploy_preview" and e.status == "approved" for e in approved.execution_log)
