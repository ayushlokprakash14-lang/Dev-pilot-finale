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



def test_gemini_thought_signature_preserved_in_memory_and_sqlite_serverless_reload(
    tmp_path, caplog
) -> None:
    """Verify full list_files -> tool response -> planner_turn preserves thought_signature without leakage."""
    import base64
    from app.agent import AgentOrchestrator
    from app.agent.session import RunManager
    from app.agent.store import SQLiteRunStore

    sig_bytes = b"\x10\x20real-gemini-thought-sig-list_files\xff\x00"
    sig_b64_fragment = base64.urlsafe_b64encode(sig_bytes).decode("ascii")[:6]
    # Also include a synthetic secret matching part of base64 to prove opaque signatures aren't corrupted
    api_secret = "AIzaTestSignatureSafetyKey123456789"
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "existing.txt").write_text("hello", encoding="utf-8")

    plan_resp = SimpleNamespace(
        parsed=ExecutionPlan(
            summary="Inspect workspace and create output.txt",
            steps=["List files", "Create output.txt"],
            expected_outcomes=["output.txt"],
        ),
        candidates=[],
    )
    list_content = types.Content(
        role="model",
        parts=[
            types.Part(thought=True, text="I should inspect workspace files first."),
            types.Part(
                function_call=types.FunctionCall(name="list_files", args={"directory": "."}),
                thought_signature=sig_bytes,
            ),
        ],
    )
    turn1_resp = SimpleNamespace(
        candidates=[types.Candidate(content=list_content)],
        function_calls=[types.FunctionCall(name="list_files", args={"directory": "."})],
    )

    sig_bytes_2 = b"\x99\x88second-turn-create-sig\x01"
    create_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    name="create_file",
                    args={"path": "output.txt", "content": "Created cleanly"},
                ),
                thought_signature=sig_bytes_2,
            )
        ],
    )
    turn2_resp = SimpleNamespace(
        candidates=[types.Candidate(content=create_content)],
        function_calls=[
            types.FunctionCall(
                name="create_file",
                args={"path": "output.txt", "content": "Created cleanly"},
            )
        ],
    )
    done_resp = SimpleNamespace(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Created output.txt after inspecting workspace.")],
                )
            )
        ],
        function_calls=[],
    )

    # 1. Normal in-memory AgentOrchestrator multi-step run
    class _RecordingModels(_FakeModels):
        def __init__(self, outcomes: list[object]) -> None:
            super().__init__(outcomes)
            self.calls: list[dict[str, object]] = []

        def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
            self.calls.append({"model": model, "contents": contents, "config": config})
            return super().generate_content(model=model, contents=contents, config=config)

    class _RecordingClient:
        def __init__(self, responses: list[object]) -> None:
            self.models = _RecordingModels(responses)

    client_mem = _RecordingClient([plan_resp, turn1_resp, turn2_resp, done_resp])
    settings_mem = Settings(
        _env_file=None,
        workspace_root=ws,
        gemini_api_key=api_secret,
        api_auth_token=sig_b64_fragment,
        gemini_retry_backoff_seconds=0.0,
    )
    policy_mem = SecurityPolicy(workspace_guard=WorkspaceGuard(ws))
    planner_mem = GeminiPlanner(settings=settings_mem, client=client_mem)

    with caplog.at_level("INFO", logger="devpilot.planner"):
        mem_result = AgentOrchestrator(
            settings=settings_mem,
            tool_registry=create_default_tool_registry(policy_mem),
            security_policy=policy_mem,
            planner=planner_mem,
        ).run("List files then create output.txt")

    assert mem_result.status == AgentState.COMPLETED
    assert (ws / "output.txt").read_text(encoding="utf-8") == "Created cleanly"

    # Turn 2 call (index 2: create_plan=0, turn1=1, turn2=2) must contain original signed list_files part
    turn2_contents = client_mem.models.calls[2]["contents"]
    assert isinstance(turn2_contents, list)
    model_turns = [c for c in turn2_contents if getattr(c, "role", None) == "model"]
    assert len(model_turns) == 1
    assert len(model_turns[0].parts) == 2
    assert model_turns[0].parts[0].thought is True
    assert model_turns[0].parts[1].function_call.name == "list_files"
    assert model_turns[0].parts[1].thought_signature == sig_bytes

    # Diagnostic logging confirmed signatures without leaking raw signature or API key
    assert "signed_fc_parts=1" in caplog.text
    assert api_secret not in caplog.text
    assert sig_bytes.decode("latin1") not in caplog.text
    assert base64.urlsafe_b64encode(sig_bytes).decode("ascii") not in caplog.text

    # 2. Serverless execution across SQLite persistent reloads between EVERY step
    ws_srv = tmp_path / "ws_srv"
    ws_srv.mkdir()
    (ws_srv / "existing.txt").write_text("hello", encoding="utf-8")
    db_path = tmp_path / "serverless_sig.db"

    srv_calls: list[dict[str, object]] = []

    class _StepCapturingModels:
        def __init__(self, resp: object) -> None:
            self._resp = resp

        def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
            srv_calls.append({"model": model, "contents": contents, "config": config})
            return self._resp

    def _run_one_serverless_step(run_id: str, resp: object) -> object:
        st = SQLiteRunStore(db_path)
        s = Settings(
            _env_file=None,
            workspace_root=ws_srv,
            run_db_path=db_path,
            gemini_api_key=api_secret,
            api_auth_token=sig_b64_fragment,
            execution_mode="serverless",
            gemini_retry_backoff_seconds=0.0,
        )
        rm = RunManager(run_store=st, execution_mode="serverless")
        client = SimpleNamespace(models=_StepCapturingModels(resp))
        return rm.step_run(
            run_id,
            settings=s,
            planner_factory=lambda cfg: GeminiPlanner(settings=cfg, client=client),
        )

    init_store = SQLiteRunStore(db_path)
    init_settings = Settings(
        _env_file=None,
        workspace_root=ws_srv,
        run_db_path=db_path,
        gemini_api_key=api_secret,
        api_auth_token=sig_b64_fragment,
        execution_mode="serverless",
        gemini_retry_backoff_seconds=0.0,
    )
    started = RunManager(run_store=init_store, execution_mode="serverless").start_run(
        "List files then create output.txt",
        settings=init_settings,
        planner_factory=lambda cfg: GeminiPlanner(settings=cfg, client=SimpleNamespace(models=_StepCapturingModels(plan_resp))),
    )

    _run_one_serverless_step(started.run_id, plan_resp)
    _run_one_serverless_step(started.run_id, turn1_resp)  # executes list_files, persists signed turn1
    _run_one_serverless_step(started.run_id, turn2_resp)  # reloads from SQLite, sends turn1 + tool resp
    final_srv = _run_one_serverless_step(started.run_id, done_resp)

    assert final_srv.status == AgentState.COMPLETED
    assert final_srv.verified is True
    assert (ws_srv / "output.txt").read_text(encoding="utf-8") == "Created cleanly"

    # Inspect exact contents passed to Gemini on Turn 2 (index 2) after SQLite reload
    reloaded_turn2_contents = srv_calls[2]["contents"]
    model_msg_turn2 = [c for c in reloaded_turn2_contents if getattr(c, "role", None) == "model"][0]
    assert len(model_msg_turn2.parts) == 2
    assert model_msg_turn2.parts[0].thought is True
    assert model_msg_turn2.parts[1].function_call.name == "list_files"
    assert model_msg_turn2.parts[1].thought_signature == sig_bytes


def test_gemini_corrupted_payload_fails_cleanly_and_bounded_history_pairs(tmp_path) -> None:
    """Corrupted persisted model payload raises non-retryable error; bounded history keeps pairs intact."""
    from app.agent.context import ContextManager
    from app.agent.llm import ConversationMessage, GeminiPlanner, PlannedToolCall, PlannerError, ToolObservation

    corrupted = ConversationMessage(
        role="model",
        tool_calls=[PlannedToolCall(name="list_files", arguments={"directory": "."})],
        raw_model_content_payload={"parts": "corrupted-non-list"},
    )
    with pytest.raises(PlannerError) as exc_info:
        GeminiPlanner._to_gemini_contents([corrupted])
    assert exc_info.value.retryable is False
    assert exc_info.value.error_code == "PLANNER_HISTORY_CORRUPTED"

    ctx = ContextManager(max_history_chars=2_000, max_history_messages=4)
    anchor = ConversationMessage(role="user", text="Objective")
    old_model = ConversationMessage(
        role="model",
        text="Old",
        tool_calls=[PlannedToolCall(name="list_files", arguments={"directory": "."})],
    )
    old_tool = ConversationMessage(
        role="tool",
        tool_results=[ToolObservation(tool_name="list_files", success=True, output={"entries": ["x" * 900]})],
    )
    recent_model = ConversationMessage(
        role="model",
        text="Recent",
        tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "a.txt"})],
    )
    recent_tool = ConversationMessage(
        role="tool",
        tool_results=[ToolObservation(tool_name="read_file", success=True, output={"content": "y" * 900})],
    )
    bounded = ctx.build_bounded_history([anchor, old_model, old_tool, recent_model, recent_tool])
    # Tail never starts with an orphaned role='tool' function_response
    tail_after_summary = bounded[2:]
    if tail_after_summary:
        assert tail_after_summary[0].role != "tool"
