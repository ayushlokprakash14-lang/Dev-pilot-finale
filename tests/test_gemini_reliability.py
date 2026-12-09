"""Phase 4 Gemini reliability tests: auth errors, rate limits, malformed output, and secret safety."""

import logging
from types import SimpleNamespace

from fastapi.testclient import TestClient
from google.genai import types
import pytest

from app.agent import AgentOrchestrator, AgentState, ConversationMessage, ExecutionPlan
from app.agent.llm import GeminiPlanner, PlannerError
from app.config import Settings
from app.main import create_app
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import create_default_tool_registry


class _FakeModels:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)

    def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.models = _FakeModels(outcomes)


def test_gemini_auth_failure_redacts_secret_and_fails_cleanly(tmp_path, caplog) -> None:
    """Auth errors never leak API keys in PlannerError, AgentRunResult, or logs."""
    secret = "AIzaSecretAuthFailureKey1234567890"
    settings = Settings(workspace_root=tmp_path, gemini_api_key=secret, max_retries=1)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    client = _FakeClient(
        [
            PermissionError(f"401 Unauthorized for key={secret}"),
            PermissionError(f"401 Unauthorized for key={secret}"),
        ]
    )
    planner = GeminiPlanner(settings=settings, client=client)
    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    )

    with caplog.at_level(logging.INFO):
        result = orchestrator.run("Inspect workspace")

    assert result.status == AgentState.FAILED
    assert result.retries_used == 0
    assert secret not in (result.error or "")
    assert secret not in str(result.model_dump())
    assert secret not in caplog.text


def test_gemini_rate_limit_and_server_errors_recover_within_retry_budget(tmp_path) -> None:
    """Transient 429/503 errors retry within max_retries and succeed when upstream recovers."""
    secret = "AIzaRateLimitSecret99999999999999"
    settings = Settings(workspace_root=tmp_path, gemini_api_key=secret, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    plan_ok = SimpleNamespace(
        parsed=ExecutionPlan(summary="Inspect", steps=["List files"]),
        candidates=[],
    )
    turn_ok = SimpleNamespace(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Workspace checked.")],
                )
            )
        ],
        function_calls=[],
    )

    client = _FakeClient(
        [
            RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded"),
            plan_ok,
            RuntimeError("503 UNAVAILABLE: temporary backend failure"),
            turn_ok,
        ]
    )
    planner = GeminiPlanner(settings=settings, client=client)
    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run("Inspect workspace")

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.retries_used == 2


def test_gemini_malformed_and_empty_responses_raise_planner_error(tmp_path) -> None:
    """Malformed JSON plans, empty responses, and invalid function calls fail safely."""
    settings = Settings(workspace_root=tmp_path, gemini_api_key="AIzaFakeKey1234567890123456")
    tools = create_default_tool_registry(SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))).list_metadata()
    plan = ExecutionPlan(summary="Test", steps=["Step 1"])
    history = [ConversationMessage(role="user", text="Test")]

    # 1. Invalid JSON plan text
    bad_plan_resp = SimpleNamespace(
        parsed=None,
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part.from_text(text="{not json")])
            )
        ],
    )
    planner_bad_plan = GeminiPlanner(settings=settings, client=_FakeClient([bad_plan_resp]))
    with pytest.raises(PlannerError):
        planner_bad_plan.create_plan(objective="Test", tools=tools)

    # 2. Empty next_turn response (safety block / no candidates) must NOT mark completed
    empty_turn_resp = SimpleNamespace(candidates=[], function_calls=[])
    planner_empty_turn = GeminiPlanner(settings=settings, client=_FakeClient([empty_turn_resp]))
    with pytest.raises(PlannerError):
        planner_empty_turn.next_turn(objective="Test", plan=plan, history=history, tools=tools)

    # 3. Malformed function call args (non-dict)
    bad_call_resp = SimpleNamespace(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[]))],
        function_calls=[SimpleNamespace(name="read_file", args="not-a-dict")],
    )
    planner_bad_call = GeminiPlanner(settings=settings, client=_FakeClient([bad_call_resp]))
    with pytest.raises(PlannerError):
        planner_bad_call.next_turn(objective="Test", plan=plan, history=history, tools=tools)

    # 4. Missing tool call name
    nameless_call_resp = SimpleNamespace(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[]))],
        function_calls=[SimpleNamespace(name="", args={"path": "a.txt"})],
    )
    planner_nameless = GeminiPlanner(settings=settings, client=_FakeClient([nameless_call_resp]))
    with pytest.raises(PlannerError):
        planner_nameless.next_turn(objective="Test", plan=plan, history=history, tools=tools)


def test_orchestrator_recovers_from_unknown_tool_and_invalid_args(tmp_path) -> None:
    """Orchestrator catches unknown tool names and invalid args, letting Gemini recover."""
    (tmp_path / "info.txt").write_text("hello", encoding="utf-8")
    settings = Settings(
        workspace_root=tmp_path,
        gemini_api_key="AIzaFakeKey1234567890123456",
        max_agent_steps=6,
        max_retries=3,
    )
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    plan_resp = SimpleNamespace(
        parsed=ExecutionPlan(summary="Read info", steps=["Read info.txt"]),
        candidates=[],
    )
    unknown_tool_resp = SimpleNamespace(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[]))],
        function_calls=[types.FunctionCall(name="shell_exec", args={"cmd": "whoami"})],
    )
    invalid_args_resp = SimpleNamespace(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[]))],
        function_calls=[types.FunctionCall(name="read_file", args={"path": "info.txt", "start_line": 0})],
    )
    valid_read_resp = SimpleNamespace(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[]))],
        function_calls=[types.FunctionCall(name="read_file", args={"path": "info.txt"})],
    )
    done_resp = SimpleNamespace(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part.from_text(text="Read info.txt.")])
            )
        ],
        function_calls=[],
    )

    planner = GeminiPlanner(
        settings=settings,
        client=_FakeClient([plan_resp, unknown_tool_resp, invalid_args_resp, valid_read_resp, done_resp]),
    )
    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run("Read info.txt")

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.retries_used == 2
    assert any(
        e.action == "tool:shell_exec" and e.details.get("error_code") == "TOOL_NOT_FOUND"
        for e in result.execution_log
    )
    assert any(
        e.action == "tool:read_file" and e.details.get("error_code") == "TOOL_VALIDATION_ERROR"
        for e in result.execution_log
    )


def test_api_never_exposes_api_key_in_error_responses(tmp_path) -> None:
    """API exception handlers scrub configured API keys even if raised inside a route."""
    secret = "AIzaVerySensitiveApiKeyValue123456"
    app = create_app(Settings(environment="test", workspace_root=tmp_path, gemini_api_key=secret))

    @app.get("/_test/secret-leak")
    async def leak_route() -> None:
        from app.models.errors import PlannerError

        raise PlannerError(
            f"Upstream failed with key {secret}",
            details={"url": f"https://example.com?key={secret}"},
        )

    client = TestClient(app)
    res = client.get("/_test/secret-leak")

    assert res.status_code == 502
    assert secret not in res.text
    assert "[REDACTED]" in res.text



def test_gemini_error_taxonomy_and_serverless_history_roundtrip(tmp_path) -> None:
    """Verify distinct error classifications and JSON round-trip preservation of raw_model_content."""
    from google.genai import types
    import httpx
    from app.agent.llm import ConversationMessage, GeminiPlanner, PlannedToolCall

    settings = Settings(
        workspace_root=tmp_path,
        gemini_api_key="AIzaFakeKey1234567890123456",
        gemini_retry_backoff_seconds=0.0,
    )
    planner = GeminiPlanner(settings=settings, client=_FakeClient([]))

    retry_quota, code_quota, _ = planner._classify_exception(
        RuntimeError("429 You exceeded your current quota, please check billing details.")
    )
    assert retry_quota is False
    assert code_quota == "PLANNER_QUOTA_EXHAUSTED"

    retry_rate, code_rate, _ = planner._classify_exception(
        RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
    )
    assert retry_rate is True
    assert code_rate == "PLANNER_RATE_LIMITED"

    retry_net, code_net, _ = planner._classify_exception(
        httpx.ConnectError("[Errno 11001] getaddrinfo failed")
    )
    assert retry_net is True
    assert code_net == "PLANNER_NETWORK_ERROR"

    retry_svc, code_svc, _ = planner._classify_exception(
        RuntimeError("503 UNAVAILABLE: backend temporary outage")
    )
    assert retry_svc is True
    assert code_svc == "PLANNER_SERVICE_ERROR"

    # Serverless Postgres/SQLite JSON round-trip preserves SDK Content parts without raw_model_content
    orig_content = types.Content(
        role="model",
        parts=[
            types.Part.from_function_call(
                name="read_file",
                args={"path": "README.md"},
            )
        ],
    )
    msg = ConversationMessage(
        role="model",
        tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "README.md"})],
        raw_model_content=orig_content,
    )
    assert msg.raw_model_content_payload is not None
    serialized = msg.model_dump(mode="json")
    restored = ConversationMessage.model_validate(serialized)
    assert restored.raw_model_content is None
    assert restored.raw_model_content_payload is not None

    contents = GeminiPlanner._to_gemini_contents([restored])
    assert len(contents) == 1
    assert isinstance(contents[0], types.Content)
    assert contents[0].parts[0].function_call.name == "read_file"
