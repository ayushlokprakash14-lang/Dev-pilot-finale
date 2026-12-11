"""Tests for content-level verification of created and edited workspace files."""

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


class _ContentPlanner(AgentPlanner):
    """Deterministic planner that returns a fixed plan and scripted turns."""

    def __init__(self, plan: ExecutionPlan, turns: list[PlannerTurn]) -> None:
        self._plan = plan
        self._turns = list(turns)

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
        return self._turns.pop(0)


def _run(tmp_path, objective: str, plan: ExecutionPlan, turns: list[PlannerTurn]):
    settings = Settings(workspace_root=tmp_path, max_agent_steps=10, max_retries=1)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    return AgentOrchestrator(
        settings=settings,
        tool_registry=create_default_tool_registry(policy),
        security_policy=policy,
        planner=_ContentPlanner(plan, turns),
    ).run(objective)


def test_missing_promised_function_fails_run(tmp_path) -> None:
    """A created file without the promised function must not end completed."""
    plan = ExecutionPlan(
        summary="Implement `word_count` in `textkit/core.py`",
        steps=["Create `textkit/core.py`"],
        expected_outcomes=["`word_count` implemented in `textkit/core.py`"],
    )
    turns = [
        PlannerTurn(
            tool_calls=[
                PlannedToolCall(
                    name="create_file",
                    arguments={
                        "path": "textkit/core.py",
                        "content": "def other_helper():\n    return 0\n",
                    },
                )
            ]
        ),
        PlannerTurn(is_complete=True, final_answer="Created textkit/core.py."),
    ]

    result = _run(
        tmp_path,
        "Build a small package with a `word_count` function in `textkit/core.py`.",
        plan,
        turns,
    )

    assert result.status == AgentState.FAILED
    assert result.verified is False
    assert result.final_summary is None
    failure_line = "declared function word_count not found in any modified file."
    assert result.stop_reason == failure_line
    assert failure_line in result.verification_results[0].evidence


def test_all_promised_files_and_symbols_end_completed(tmp_path) -> None:
    """A run that writes every promised file and symbol still ends completed."""
    plan = ExecutionPlan(
        summary="Implement `slugify` and `word_count` in `textkit/core.py` with tests",
        steps=["Create `textkit/core.py`", "Create `tests/test_core.py`"],
        expected_outcomes=[
            "`slugify` and `word_count` in `textkit/core.py`",
            "`tests/test_core.py` covers both functions",
        ],
    )
    core_source = (
        "def slugify(value):\n"
        "    return value\n\n"
        "def word_count(value):\n"
        "    return len(value.split())\n"
    )
    test_source = (
        "from textkit.core import slugify, word_count\n\n"
        "def test_slugify():\n"
        "    assert slugify('x') == 'x'\n\n"
        "def test_word_count():\n"
        "    assert word_count('a b') == 2\n"
    )
    turns = [
        PlannerTurn(
            tool_calls=[
                PlannedToolCall(
                    name="create_file",
                    arguments={"path": "textkit/core.py", "content": core_source},
                ),
                PlannedToolCall(
                    name="create_file",
                    arguments={"path": "tests/test_core.py", "content": test_source},
                ),
            ]
        ),
        PlannerTurn(is_complete=True, final_answer="Created textkit and its tests."),
    ]

    result = _run(
        tmp_path,
        "Build `textkit` with `slugify` and `word_count` functions and pytest tests.",
        plan,
        turns,
    )

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.verification_results[0].status.value == "passed"


def test_empty_created_file_is_rejected(tmp_path) -> None:
    """A created text file that is empty or whitespace-only fails verification."""
    plan = ExecutionPlan(
        summary="Create `textkit/empty.py`",
        steps=["Create `textkit/empty.py`"],
        expected_outcomes=["`textkit/empty.py` exists"],
    )
    turns = [
        PlannerTurn(
            tool_calls=[
                PlannedToolCall(
                    name="create_file",
                    arguments={"path": "textkit/empty.py", "content": "   \n\t\n"},
                )
            ]
        ),
        PlannerTurn(is_complete=True, final_answer="Created textkit/empty.py."),
    ]

    result = _run(tmp_path, "Create `textkit/empty.py` for the package.", plan, turns)

    assert result.status == AgentState.FAILED
    assert result.verified is False
    assert any(
        "textkit/empty.py is empty or whitespace-only" in item
        for item in result.verification_results[0].evidence
    )


def test_test_file_must_reference_promised_function(tmp_path) -> None:
    """When tests are requested, the test file must mention the promised function."""
    plan = ExecutionPlan(
        summary="Implement `slugify` in `textkit/core.py`",
        steps=["Create `textkit/core.py`", "Create `tests/test_core.py`"],
        expected_outcomes=[
            "`slugify` in `textkit/core.py`",
            "`tests/test_core.py` added",
        ],
    )
    turns = [
        PlannerTurn(
            tool_calls=[
                PlannedToolCall(
                    name="create_file",
                    arguments={
                        "path": "textkit/core.py",
                        "content": "def slugify(value):\n    return value\n",
                    },
                ),
                PlannedToolCall(
                    name="create_file",
                    arguments={
                        "path": "tests/test_core.py",
                        "content": "def test_placeholder():\n    assert True\n",
                    },
                ),
            ]
        ),
        PlannerTurn(is_complete=True, final_answer="Created slugify and a test file."),
    ]

    result = _run(
        tmp_path,
        "Write a `slugify` function in `textkit/core.py` and a pytest file `tests/test_core.py`.",
        plan,
        turns,
    )

    assert result.status == AgentState.FAILED
    assert result.verified is False
    assert any(
        "tests/test_core.py does not reference declared function slugify." in item
        for item in result.verification_results[0].evidence
    )
