"""Tests for GeminiPlanner integration with the official google-genai SDK."""

from types import SimpleNamespace

from google.genai import types
import pytest

from app.agent.llm import (
    ConversationMessage,
    ExecutionPlan,
    GeminiPlanner,
    PlannerError,
    ToolObservation,
)
from app.config import Settings
from app.models.errors import ConfigurationError
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import create_default_tool_registry


class _FakeModels:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeGenAIClient:
    def __init__(self, responses: list[object]) -> None:
        self.models = _FakeModels(responses)


def test_gemini_planner_requires_api_key_when_no_client_injected(tmp_path) -> None:
    """GeminiPlanner raises ConfigurationError if gemini_api_key is unset."""
    settings = Settings(workspace_root=tmp_path, gemini_api_key=None)
    with pytest.raises(ConfigurationError):
        GeminiPlanner(settings=settings)


def test_gemini_planner_create_plan_and_next_turn(tmp_path) -> None:
    """GeminiPlanner builds structured plan configs, tool declarations, and function responses."""
    settings = Settings(
        workspace_root=tmp_path,
        gemini_api_key="AIzaFakeKey12345678901234567890",
        gemini_model="gemini-2.5-flash",
    )
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    tools = create_default_tool_registry(policy).list_metadata()

    plan_response = SimpleNamespace(
        parsed=ExecutionPlan(summary="Inspect repo", steps=["Call list_files"]),
        candidates=[],
    )
    fn_call_content = types.Content(
        role="model",
        parts=[types.Part.from_function_call(name="list_files", args={"directory": "."})],
    )
    turn1_response = SimpleNamespace(
        candidates=[types.Candidate(content=fn_call_content)],
        function_calls=[types.FunctionCall(name="list_files", args={"directory": "."})],
    )
    final_content = types.Content(
        role="model",
        parts=[types.Part.from_text(text="Listed workspace files.")],
    )
    turn2_response = SimpleNamespace(
        candidates=[types.Candidate(content=final_content)],
        function_calls=[],
    )

    fake_client = _FakeGenAIClient([plan_response, turn1_response, turn2_response])
    planner = GeminiPlanner(settings=settings, client=fake_client)

    plan = planner.create_plan(objective="List project files", tools=tools)
    assert plan.summary == "Inspect repo"
    assert plan.steps == ["Call list_files"]

    history = [ConversationMessage(role="user", text="List project files")]
    turn1 = planner.next_turn(
        objective="List project files",
        plan=plan,
        history=history,
        tools=tools,
    )
    assert turn1.is_complete is False
    assert len(turn1.tool_calls) == 1
    assert turn1.tool_calls[0].name == "list_files"

    # Verify tool schema declarations were passed
    turn1_config = fake_client.models.calls[1]["config"]
    assert isinstance(turn1_config, types.GenerateContentConfig)
    assert turn1_config.tools is not None
    declared_names = [fn.name for fn in turn1_config.tools[0].function_declarations]
    assert set(declared_names) == {
        "list_files",
        "read_file",
        "create_file",
        "edit_file",
        "delete_file",
    }

    history.append(
        ConversationMessage(
            role="model",
            tool_calls=turn1.tool_calls,
            raw_model_content=turn1.raw_model_content,
        )
    )
    history.append(
        ConversationMessage(
            role="tool",
            tool_results=[
                ToolObservation(
                    tool_name="list_files",
                    arguments={"directory": "."},
                    success=True,
                    output={"entries": []},
                )
            ],
        )
    )

    turn2 = planner.next_turn(
        objective="List project files",
        plan=plan,
        history=history,
        tools=tools,
    )
    assert turn2.is_complete is True
    assert turn2.final_answer == "Listed workspace files."


def test_gemini_planner_redacts_api_key_from_errors(tmp_path) -> None:
    """Upstream SDK errors never leak the configured Gemini API key."""
    secret = "AIzaSecretTestKey999999999999999"
    settings = Settings(workspace_root=tmp_path, gemini_api_key=secret)
    fake_client = _FakeGenAIClient(
        [RuntimeError(f"Auth failed with key {secret} on endpoint")]
    )
    planner = GeminiPlanner(settings=settings, client=fake_client)

    with pytest.raises(PlannerError) as exc_info:
        planner.create_plan(objective="Inspect project", tools=[])

    assert secret not in exc_info.value.message
    assert "[REDACTED]" in exc_info.value.message
