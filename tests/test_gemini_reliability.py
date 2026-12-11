"""Phase 4 Gemini reliability tests: auth errors, rate limits, malformed output, and secret safety."""

import base64
import logging
import os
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


def test_exact_create_file_read_file_verify_sequence_preserves_signature_local_and_serverless_sqlite(
    tmp_path, caplog
) -> None:
    """Reproduce user request -> create_file -> read_file -> verify locally & via serverless SQLite reloads."""
    from app.agent.store import SQLiteRunStore

    api_secret = "AIzaExactCreateReadSecretKey1234567890"
    sig_create = b"\x11\x22create-file-signature\x33\x44"
    sig_read = b"\x55\x66read-file-signature\x77\x88"
    objective = (
        "Create a file named DESKPILOT_TEST.md in the current workspace.\n\n"
        "Write the following information:\n"
        "- Project: DeskPilot\n"
        "- Environment: Vercel Cloud\n"
        "- Test: Workspace file creation\n"
        "- Purpose: Verify agent execution and file persistence.\n\n"
        "After creating the file, read it back and verify that all contents match the requested information.\n\n"
        "Do not modify or delete existing files."
    )
    expected_md = (
        "- Project: DeskPilot\n"
        "- Environment: Vercel Cloud\n"
        "- Test: Workspace file creation\n"
        "- Purpose: Verify agent execution and file persistence.\n"
    )

    def _build_responses():
        plan_resp = SimpleNamespace(
            parsed=ExecutionPlan(
                summary="Create DESKPILOT_TEST.md and verify by reading it back.",
                steps=["Create DESKPILOT_TEST.md", "Read back DESKPILOT_TEST.md"],
                expected_outcomes=["DESKPILOT_TEST.md"],
            ),
            candidates=[],
        )
        create_resp = SimpleNamespace(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id="fc_create_1",
                                    name="create_file",
                                    args={"path": "DESKPILOT_TEST.md", "content": expected_md},
                                ),
                                thought_signature=sig_create,
                            )
                        ],
                    )
                )
            ],
            function_calls=[
                types.FunctionCall(
                    id="fc_create_1",
                    name="create_file",
                    args={"path": "DESKPILOT_TEST.md", "content": expected_md},
                )
            ],
        )
        read_resp = SimpleNamespace(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id="fc_read_2",
                                    name="read_file",
                                    args={"path": "DESKPILOT_TEST.md"},
                                ),
                                thought_signature=sig_read,
                            )
                        ],
                    )
                )
            ],
            function_calls=[
                types.FunctionCall(
                    id="fc_read_2",
                    name="read_file",
                    args={"path": "DESKPILOT_TEST.md"},
                )
            ],
        )
        done_resp = SimpleNamespace(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text="Created and verified DESKPILOT_TEST.md.")],
                    )
                )
            ],
            function_calls=[],
        )
        return [plan_resp, create_resp, read_resp, done_resp]

    # 1. Local orchestrator execution path
    ws_local = tmp_path / "ws_local"
    ws_local.mkdir()
    local_calls: list[dict[str, object]] = []
    local_outcomes = _build_responses()

    class _LocalModels:
        def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
            local_calls.append({"model": model, "contents": contents, "config": config})
            return local_outcomes.pop(0)

    settings_local = Settings(
        _env_file=None,
        workspace_root=ws_local,
        gemini_api_key=api_secret,
        gemini_retry_backoff_seconds=0.0,
    )
    policy_local = SecurityPolicy(workspace_guard=WorkspaceGuard(ws_local))
    planner_local = GeminiPlanner(
        settings=settings_local,
        client=SimpleNamespace(models=_LocalModels()),
    )
    local_res = AgentOrchestrator(
        settings=settings_local,
        tool_registry=create_default_tool_registry(policy_local),
        security_policy=policy_local,
        planner=planner_local,
    ).run(objective)

    assert local_res.status == AgentState.COMPLETED
    assert local_res.verified is True
    assert (ws_local / "DESKPILOT_TEST.md").read_text(encoding="utf-8") == expected_md
    assert [c.function_response.id for c in [p for p in local_calls[2]["contents"][2].parts]] == ["fc_create_1"]
    assert local_calls[2]["contents"][1].parts[0].thought_signature == sig_create

    # 2. Serverless SQLite cold-instance execution path via FastAPI /step
    ws_srv = tmp_path / "ws_srv"
    ws_srv.mkdir()
    db_path = tmp_path / "srv_exact.db"
    ws_cfg_path = tmp_path / "srv_ws.json"
    srv_responses = _build_responses()
    srv_outbound: list[Any] = []

    def _build_serverless_app(resp: object):
        cfg = Settings(
            _env_file=None,
            workspace_root=ws_srv,
            run_db_path=db_path,
            workspace_config_path=ws_cfg_path,
            execution_mode="serverless",
            gemini_api_key=api_secret,
            gemini_retry_backoff_seconds=0.0,
        )
        app_instance = create_app(cfg, run_store_override=SQLiteRunStore(db_path))

        class _StepModels:
            def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
                srv_outbound.append(contents)
                return resp

        app_instance.state.planner_factory = lambda s: GeminiPlanner(
            settings=s,
            client=SimpleNamespace(models=_StepModels()),
        )
        return app_instance

    with caplog.at_level("INFO"):
        with TestClient(_build_serverless_app(srv_responses[0])) as client_plan:
            run_id = client_plan.post("/api/v1/agent/runs", json={"objective": objective}).json()["run_id"]
            assert client_plan.post(f"/api/v1/agent/runs/{run_id}/step").json()["status"] == "executing"

        with TestClient(_build_serverless_app(srv_responses[1])) as client_create:
            step_create = client_create.post(f"/api/v1/agent/runs/{run_id}/step").json()
            assert step_create["status"] == "executing"
            assert (ws_srv / "DESKPILOT_TEST.md").exists()

        with TestClient(_build_serverless_app(srv_responses[2])) as client_read:
            step_read = client_read.post(f"/api/v1/agent/runs/{run_id}/step").json()
            assert step_read["status"] == "executing"

        with TestClient(_build_serverless_app(srv_responses[3])) as client_done:
            final_srv = client_done.post(f"/api/v1/agent/runs/{run_id}/step").json()
            assert final_srv["status"] == "completed"
            assert final_srv["verified"] is True

    # Verify outbound turn after create_file reload retains signature, payload source, and call_id pairing
    turn_after_create = srv_outbound[2]
    assert turn_after_create[1].role == "model"
    assert turn_after_create[1].parts[0].function_call.name == "create_file"
    assert turn_after_create[1].parts[0].thought_signature == sig_create
    assert turn_after_create[2].role == "user"
    assert turn_after_create[2].parts[0].function_response.name == "create_file"
    assert turn_after_create[2].parts[0].function_response.id == "fc_create_1"

    # Verify Stage A-E diagnostics logged cleanly without leaking signatures or secrets
    for marker in (
        "Stage A SDK response received",
        "Stage B ConversationMessage appended",
        "Stage C persisted conversation history",
        "Stage D loaded conversation history",
        "Stage E outbound Gemini request",
        "paired_fr_parts=1",
        "model_sources=payload",
    ):
        assert marker in caplog.text
    assert api_secret not in caplog.text
    assert base64.b64encode(sig_create).decode("ascii") not in caplog.text
    assert base64.b64encode(sig_read).decode("ascii") not in caplog.text


@pytest.mark.skipif(
    os.getenv("DEVPILOT_RUN_LIVE_GEMINI_TESTS") != "1"
    or not Settings().is_gemini_configured,
    reason="Manual live Gemini integration test; set DEVPILOT_RUN_LIVE_GEMINI_TESTS=1 with DEVPILOT_GEMINI_API_KEY.",
)
def test_live_gemini_multi_turn_create_read_verify_manual(tmp_path) -> None:
    """Manual live Gemini API check exercising create_file -> read_file -> verify across /step reloads."""
    from app.agent.store import SQLiteRunStore

    base = Settings()
    ws = tmp_path / "live_ws"
    ws.mkdir()
    db_path = tmp_path / "live_runs.db"
    cfg = Settings(
        _env_file=None,
        workspace_root=ws,
        run_db_path=db_path,
        workspace_config_path=tmp_path / "live_ws.json",
        execution_mode="serverless",
        gemini_api_key=base.gemini_api_key,
        gemini_model=base.gemini_model,
    )
    objective = (
        "Create a file named DESKPILOT_TEST.md in the current workspace.\n\n"
        "Write the following information:\n"
        "- Project: DeskPilot\n"
        "- Environment: Vercel Cloud\n"
        "- Test: Workspace file creation\n"
        "- Purpose: Verify agent execution and file persistence.\n\n"
        "After creating the file, read it back and verify that all contents match the requested information.\n\n"
        "Do not modify or delete existing files."
    )
    app_instance = create_app(cfg, run_store_override=SQLiteRunStore(db_path))
    with TestClient(app_instance) as client:
        run_id = client.post("/api/v1/agent/runs", json={"objective": objective}).json()["run_id"]
        final = {}
        for _ in range(8):
            final = client.post(f"/api/v1/agent/runs/{run_id}/step").json()
            if final["status"] in {"completed", "failed", "interrupted", "awaiting_approval"}:
                break
        assert final.get("status") == "completed", f"Live run failed: {final.get('error')}"
        assert final.get("verified") is True
        content = (ws / "DESKPILOT_TEST.md").read_text(encoding="utf-8")
        assert "DeskPilot" in content
        assert "Vercel Cloud" in content


def test_persisted_thought_signature_round_trip_is_byte_identical(tmp_path) -> None:
    """Store scrub/JSON round trip keeps thought_signature bytes exact via google-genai mode=json."""
    from app.agent import AgentSession
    from app.agent.store import SQLiteRunStore
    from app.agent.llm import PlannedToolCall

    sig = b"\x00\xff\x10store-round-trip-signature\xfe\x01\x80"
    content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(name="read_file", args={"path": "README.md"}),
                thought_signature=sig,
            )
        ],
    )
    payload = content.model_dump(mode="json")
    serialized_sig = payload["parts"][0].get("thought_signature") or payload["parts"][0].get(
        "thoughtSignature"
    )
    # google-genai already base64-encodes bytes under mode="json"; prove it here.
    assert isinstance(serialized_sig, str)
    assert base64.urlsafe_b64decode(serialized_sig) == sig

    store = SQLiteRunStore(tmp_path / "signature_roundtrip.db")
    session = AgentSession(
        run_id="signature-roundtrip",
        objective="Read README.md",
        history=[
            ConversationMessage(
                role="model",
                tool_calls=[PlannedToolCall(name="read_file", arguments={"path": "README.md"})],
                raw_model_content=content,
            )
        ],
    )
    store.save_session(session, extra_secrets=("AIzaFakeSecretForScrub123456",))

    restored = store.get_session(session.run_id)
    assert restored is not None
    assert restored.history[0].raw_model_content is None
    assert restored.history[0].raw_model_content_payload is not None

    contents = GeminiPlanner._to_gemini_contents(restored.history)
    rebuilt_part = contents[0].parts[0]
    assert rebuilt_part.function_call.name == "read_file"
    assert rebuilt_part.thought_signature == sig


def test_multi_step_reload_reconstructs_model_turns_from_payload_not_fallback(tmp_path) -> None:
    """Persisted multi-step turns with payloads never take the unsigned from_function_call fallback."""
    from app.agent import AgentSession
    from app.agent.llm import PlannedToolCall, ToolObservation
    from app.agent.store import SQLiteRunStore

    sig_list = b"\x01list-files-signed\x02"
    sig_create = b"\x03create-file-signed\x04"
    list_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(name="list_files", args={"directory": "."}),
                thought_signature=sig_list,
            )
        ],
    )
    create_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    name="create_file", args={"path": "note.txt", "content": "ok\n"}
                ),
                thought_signature=sig_create,
            )
        ],
    )

    store = SQLiteRunStore(tmp_path / "multi_step_fallback.db")
    session = AgentSession(
        run_id="multi-step-payload-only",
        objective="List files then create note.txt",
        steps_executed=2,
        history=[
            ConversationMessage(role="user", text="List files then create note.txt"),
            ConversationMessage(
                role="model",
                tool_calls=[PlannedToolCall(name="list_files", arguments={"directory": "."})],
                raw_model_content=list_content,
            ),
            ConversationMessage(
                role="tool",
                tool_results=[
                    ToolObservation(tool_name="list_files", success=True, output={"entries": []})
                ],
            ),
            ConversationMessage(
                role="model",
                tool_calls=[
                    PlannedToolCall(name="create_file", arguments={"path": "note.txt", "content": "ok\n"})
                ],
                raw_model_content=create_content,
            ),
            ConversationMessage(
                role="tool",
                tool_results=[
                    ToolObservation(tool_name="create_file", success=True, output={"path": "note.txt"})
                ],
            ),
        ],
    )
    store.save_session(session)

    restored = store.get_session(session.run_id)
    assert restored is not None
    assert all(msg.raw_model_content_payload is not None for msg in restored.history if msg.role == "model")

    contents, model_sources = GeminiPlanner._to_gemini_contents_with_sources(restored.history)
    assert model_sources == ["payload", "payload"]
    assert "fallback" not in model_sources

    model_turns = [c for c in contents if c.role == "model"]
    assert len(model_turns) == 2
    assert model_turns[0].parts[0].thought_signature == sig_list
    assert model_turns[1].parts[0].thought_signature == sig_create
