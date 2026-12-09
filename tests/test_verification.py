"""Tests for WorkspaceFileVerifier and orchestrator execution verification."""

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
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import ToolMetadata, create_default_tool_registry
from app.verification import FileExpectation, VerificationStatus, WorkspaceFileVerifier


def test_workspace_file_verifier_checks_disk_state(tmp_path) -> None:
    """WorkspaceFileVerifier detects missing files, missing edit snippets, and confirmed deletes."""
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))

    (tmp_path / "created.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "edited.txt").write_text("updated value", encoding="utf-8")

    passing = WorkspaceFileVerifier(
        security_policy=policy,
        expectations=[
            FileExpectation(path="created.txt", action="create_file", expected_min_bytes=5),
            FileExpectation(
                path="edited.txt",
                action="edit_file",
                expected_substring="updated value",
            ),
            FileExpectation(path="gone.txt", action="delete_file"),
        ],
    ).verify()
    assert passing.status == VerificationStatus.PASSED
    assert len(passing.evidence) == 3

    # Remove created.txt from disk and verify failure is detected
    (tmp_path / "created.txt").unlink()
    failing = WorkspaceFileVerifier(
        security_policy=policy,
        expectations=[
            FileExpectation(path="created.txt", action="create_file", expected_min_bytes=5),
        ],
    ).verify()
    assert failing.status == VerificationStatus.FAILED
    assert "missing on disk" in failing.evidence[0]


def test_orchestrator_fails_if_disk_verification_fails(tmp_path) -> None:
    """Orchestrator must not report COMPLETED if workspace disk verification fails."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=5)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    class _VanishingFilePlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(summary="Create and vanish", steps=["Create output.txt"])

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
                            arguments={"path": "output.txt", "content": "hello"},
                        )
                    ]
                )
            # Simulate external deletion right before Gemini claims completion
            (tmp_path / "output.txt").unlink()
            return PlannerTurn(is_complete=True, final_answer="Created output.txt.")

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=_VanishingFilePlanner(),
    ).run("Create output.txt")

    assert result.status == AgentState.FAILED
    assert result.verified is False
    assert result.final_summary is None
    assert result.verification_results[0].status == VerificationStatus.FAILED
