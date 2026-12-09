"""Phase 6 tests: intelligent planning, context management, replanning, and independent verification."""

from types import SimpleNamespace

from google.genai import types

from app.agent import (
    AgentOrchestrator,
    AgentPlanner,
    AgentState,
    ContextManager,
    ConversationMessage,
    ExecutionPlan,
    GeminiPlanner,
    PlannedToolCall,
    PlannerTurn,
)
from app.config import Settings
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import ToolMetadata, create_default_tool_registry
from app.verification import VerificationStatus


class _FakeModels:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeGenAIClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.models = _FakeModels(outcomes)


def _plan_resp(plan: ExecutionPlan) -> SimpleNamespace:
    return SimpleNamespace(parsed=plan, candidates=[])


def _tool_resp(name: str, args: dict, *, text: str | None = None, private_thought: str | None = None) -> SimpleNamespace:
    parts = []
    if private_thought:
        parts.append(types.Part(text=private_thought, thought=True))
    if text:
        parts.append(types.Part.from_text(text=text))
    parts.append(types.Part.from_function_call(name=name, args=args))
    return SimpleNamespace(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))],
        function_calls=[types.FunctionCall(name=name, args=args)],
    )


def _text_resp(text: str, *, private_thought: str | None = None) -> SimpleNamespace:
    parts = []
    if private_thought:
        parts.append(types.Part(text=private_thought, thought=True))
    parts.append(types.Part.from_text(text=text))
    return SimpleNamespace(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))],
        function_calls=[],
    )


def test_multi_step_dependent_planning_with_workspace_context_and_transparency(tmp_path) -> None:
    """Planner receives initial workspace context, strips private thoughts, and logs rationales."""
    (tmp_path / "notes.txt").write_text("draft=1\n", encoding="utf-8")
    settings = Settings(workspace_root=tmp_path, gemini_api_key="AIzaMockPhase6Key1234567890")
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    initial_plan = ExecutionPlan(
        summary="Inspect notes.txt then update draft=2 and create summary.md",
        steps=["Read notes.txt", "Edit notes.txt", "Create summary.md"],
        missing_information=["Current contents of notes.txt"],
        expected_outcomes=["notes.txt updated", "summary.md created"],
    )
    fake_client = _FakeGenAIClient(
        [
            _plan_resp(initial_plan),
            _tool_resp(
                "read_file",
                {"path": "notes.txt"},
                text="Reading notes.txt to verify current draft value.",
                private_thought="SECRET_PRIVATE_CHAIN_OF_THOUGHT",
            ),
            _tool_resp(
                "edit_file",
                {"path": "notes.txt", "target": "draft=1", "replacement": "draft=2"},
                text="Updating draft=1 to draft=2.",
            ),
            _tool_resp(
                "create_file",
                {"path": "summary.md", "content": "# Summary\nUpdated draft to 2.\n"},
                text="Creating summary.md deliverable.",
            ),
            _text_resp(
                "Updated notes.txt and created summary.md.",
                private_thought="ANOTHER_PRIVATE_THOUGHT",
            ),
        ]
    )

    planner = GeminiPlanner(settings=settings, client=fake_client)
    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run("Update notes.txt and create summary.md")

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.modified_files == ["notes.txt", "summary.md"]
    assert result.stop_reason is not None
    # Initial workspace snapshot was injected into create_plan prompt
    assert "notes.txt (file)" in str(fake_client.models.calls[0]["contents"])
    # Private thought parts must never leak into logs or summary
    assert "SECRET_PRIVATE_CHAIN_OF_THOUGHT" not in str(result.model_dump())
    assert "ANOTHER_PRIVATE_THOUGHT" not in str(result.model_dump())
    # Rationale & intent transparency entries recorded
    assert any(e.action == "step_intent" for e in result.execution_log)
    assert any(
        e.action == "tool:edit_file" and "Updating draft=1" in str(e.details.get("rationale", ""))
        for e in result.execution_log
    )


def test_context_read_caching_and_stale_invalidation(tmp_path) -> None:
    """Unchanged reads use ContextManager cache; edits invalidate stale observations immediately."""
    target = tmp_path / "data.txt"
    target.write_text("v1\n", encoding="utf-8")

    settings = Settings(workspace_root=tmp_path, max_agent_steps=8)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    class _CacheAwarePlanner(AgentPlanner):
        def __init__(self) -> None:
            self.observed_outputs: list[dict] = []

        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(summary="Read, cache, mutate, re-read", steps=["Read", "Read", "Edit", "Read"])

        def next_turn(
            self,
            *,
            objective: str,
            plan: ExecutionPlan,
            history: list[ConversationMessage],
            tools: list[ToolMetadata],
        ) -> PlannerTurn:
            if history[-1].role == "tool":
                self.observed_outputs.append(history[-1].tool_results[0].output or {})

            step_num = len(self.observed_outputs)
            if step_num in (0, 1):
                return PlannerTurn(
                    tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "data.txt"})]
                )
            if step_num == 2:
                return PlannerTurn(
                    tool_calls=[
                        PlannedToolCall(
                            name="edit_file",
                            arguments={"path": "data.txt", "target": "v1", "replacement": "v2"},
                        )
                    ]
                )
            if step_num == 3:
                return PlannerTurn(
                    tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "data.txt"})]
                )
            return PlannerTurn(is_complete=True, final_answer="Verified fresh v2 after edit.")

    planner = _CacheAwarePlanner()
    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run("Inspect and update data.txt")

    assert result.status == AgentState.COMPLETED
    # 1st read hit disk, 2nd unchanged read served from cache, 4th read after edit hit fresh disk!
    assert planner.observed_outputs[0].get("cached") is None
    assert planner.observed_outputs[1].get("cached") is True
    assert planner.observed_outputs[3].get("cached") is None
    assert planner.observed_outputs[3]["content"] == "v2"
    assert any(e.status == "cached_unchanged" for e in result.execution_log)


def test_context_manager_bounds_large_history() -> None:
    """ContextManager trims older turns while preserving initial plan and compact context summary."""
    ctx = ContextManager(max_history_chars=2_000, max_history_messages=5)
    history = [
        ConversationMessage(role="user", text="Objective: build module"),
        *[
            ConversationMessage(
                role="user",
                text=f"Turn {i}: " + ("x" * 350),
            )
            for i in range(10)
        ],
    ]
    bounded = ctx.build_bounded_history(history)
    assert len(bounded) <= 5
    assert bounded[0].text == "Objective: build module"
    assert "Context Summary" in (bounded[1].text or "")


def test_replanning_after_tool_failure_adapts_and_completes(tmp_path) -> None:
    """When a structural tool error occurs, GeminiPlanner.replan revises the plan and recovers."""
    (tmp_path / "real_config.txt").write_text("PORT=8000\n", encoding="utf-8")
    settings = Settings(
        workspace_root=tmp_path,
        gemini_api_key="AIzaMockReplanKey1234567890",
        max_agent_steps=8,
        max_retries=3,
    )
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    plan_v1 = ExecutionPlan(
        summary="Edit config.txt",
        steps=["Edit config.txt"],
        expected_outcomes=["real_config.txt updated"],
    )
    plan_v2 = ExecutionPlan(
        summary="Fallback to real_config.txt after config.txt missing",
        steps=["Read real_config.txt", "Edit real_config.txt"],
        expected_outcomes=["real_config.txt updated"],
        revision=2,
        replan_reason="File does not exist: config.txt",
    )

    fake_client = _FakeGenAIClient(
        [
            _plan_resp(plan_v1),
            _tool_resp("edit_file", {"path": "config.txt", "target": "8000", "replacement": "9000"}),
            _plan_resp(plan_v2),  # GeminiPlanner.replan call!
            _tool_resp(
                "edit_file",
                {"path": "real_config.txt", "target": "PORT=8000", "replacement": "PORT=9000"},
            ),
            _text_resp("Adapted to real_config.txt and updated PORT to 9000."),
        ]
    )

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=GeminiPlanner(settings=settings, client=fake_client),
    ).run("Update port in real_config.txt")

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.plan is not None
    assert result.plan.revision == 2
    assert (tmp_path / "real_config.txt").read_text(encoding="utf-8") == "PORT=9000\n"
    assert any(e.action == "replan" and e.status == "replanned" for e in result.execution_log)


def test_parallel_mutation_conflict_is_prevented(tmp_path) -> None:
    """Conflicting parallel mutations to the same file in one turn are blocked cleanly."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=6, max_retries=3)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    class _ParallelConflictPlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(summary="Create conflict", steps=["Create file"])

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
                        PlannedToolCall(name="create_file", arguments={"path": "one.txt", "content": "first"}),
                        PlannedToolCall(name="create_file", arguments={"path": "one.txt", "content": "second"}),
                    ]
                )
            return PlannerTurn(is_complete=True, final_answer="Created one.txt.")

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=_ParallelConflictPlanner(),
    ).run("Create one.txt")

    assert result.status == AgentState.COMPLETED
    assert (tmp_path / "one.txt").read_text(encoding="utf-8") == "first"
    assert any(
        e.status == "skipped_parallel_conflict"
        and e.details.get("error_code") == "PARALLEL_MUTATION_CONFLICT"
        for e in result.execution_log
    )


def test_independent_verification_detects_partial_and_unmet_objectives(tmp_path) -> None:
    """Verifier rejects planner claims when requested files are missing or only partially created."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=6)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    # 1. Partial completion: objective asks for alpha.txt and beta.txt, planner creates only alpha.txt
    class _PartialPlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(summary="Create two files", steps=["Create alpha.txt", "Create beta.txt"])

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
                        PlannedToolCall(name="create_file", arguments={"path": "alpha.txt", "content": "A"})
                    ]
                )
            return PlannerTurn(is_complete=True, final_answer="Created both files!")

    partial = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=_PartialPlanner(),
    ).run("Create alpha.txt and beta.txt")

    assert partial.status == AgentState.FAILED
    assert partial.verified is False
    assert partial.final_summary is None
    assert partial.verification_results[0].status == VerificationStatus.PARTIAL
    assert any("beta.txt" in item for item in partial.verification_results[0].evidence)

    # 2. Zero-action false claim: planner claims completion without creating requested file
    class _LyingPlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(summary="Create gamma.txt", steps=["Create gamma.txt"])

        def next_turn(
            self,
            *,
            objective: str,
            plan: ExecutionPlan,
            history: list[ConversationMessage],
            tools: list[ToolMetadata],
        ) -> PlannerTurn:
            return PlannerTurn(is_complete=True, final_answer="Successfully created gamma.txt!")

    lying = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=_LyingPlanner(),
    ).run("Create gamma.txt")

    assert lying.status == AgentState.FAILED
    assert lying.verified is False
    assert lying.final_summary is None
    assert lying.verification_results[0].status == VerificationStatus.FAILED
    assert any("gamma.txt" in item for item in lying.verification_results[0].evidence)
