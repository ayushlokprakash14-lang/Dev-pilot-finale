"""Phase 4 end-to-end tests covering file lifecycle, verification, approvals, and failures."""

from types import SimpleNamespace

from fastapi.testclient import TestClient
from google.genai import types

from app.agent import AgentOrchestrator, AgentState, ExecutionPlan
from app.agent.llm import GeminiPlanner
from app.config import Settings
from app.main import create_app
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import create_default_tool_registry
from app.verification import FileExpectation, VerificationStatus, WorkspaceFileVerifier


class _FakeModels:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)

    def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeGenAIClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.models = _FakeModels(outcomes)


def _plan_resp(summary: str, steps: list[str]) -> SimpleNamespace:
    return SimpleNamespace(parsed=ExecutionPlan(summary=summary, steps=steps), candidates=[])


def _tool_resp(name: str, args: dict) -> SimpleNamespace:
    content = types.Content(
        role="model",
        parts=[types.Part.from_function_call(name=name, args=args)],
    )
    return SimpleNamespace(
        candidates=[types.Candidate(content=content)],
        function_calls=[types.FunctionCall(name=name, args=args)],
    )


def _text_resp(text: str) -> SimpleNamespace:
    content = types.Content(role="model", parts=[types.Part.from_text(text=text)])
    return SimpleNamespace(candidates=[types.Candidate(content=content)], function_calls=[])


def test_e2e_file_creation_and_verification(tmp_path) -> None:
    """E2E: Gemini-planned file creation succeeds and passes SHA-256 disk verification."""
    settings = Settings(workspace_root=tmp_path, gemini_api_key="AIzaMockKey123456789012345")
    client = _FakeGenAIClient(
        [
            _plan_resp("Create greeting module", ["Create greet.py"]),
            _tool_resp("create_file", {"path": "greet.py", "content": "def hi():\n    return 'ok'\n"}),
            _text_resp("Created greet.py."),
        ]
    )
    app = create_app(settings)
    app.state.planner_factory = lambda s: GeminiPlanner(settings=s, client=client)
    api = TestClient(app)

    res = api.post("/api/v1/agent/run", json={"objective": "Create greet.py"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == AgentState.COMPLETED
    assert body["verified"] is True
    assert body["modified_files"] == ["greet.py"]
    assert (tmp_path / "greet.py").read_text(encoding="utf-8") == "def hi():\n    return 'ok'\n"


def test_e2e_file_editing_and_verification(tmp_path) -> None:
    """E2E: Inspect, edit existing file, and verify edited snippet on disk."""
    (tmp_path / "config.txt").write_text("MODE=dev\n", encoding="utf-8")
    settings = Settings(workspace_root=tmp_path, gemini_api_key="AIzaMockKey123456789012345")
    client = _FakeGenAIClient(
        [
            _plan_resp("Update config mode", ["Read config.txt", "Edit MODE to prod"]),
            _tool_resp("read_file", {"path": "config.txt"}),
            _tool_resp("edit_file", {"path": "config.txt", "target": "MODE=dev", "replacement": "MODE=prod"}),
            _text_resp("Updated MODE to prod."),
        ]
    )
    app = create_app(settings)
    app.state.planner_factory = lambda s: GeminiPlanner(settings=s, client=client)
    api = TestClient(app)

    res = api.post("/api/v1/agent/run", json={"objective": "Switch MODE to prod"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == AgentState.COMPLETED
    assert body["verified"] is True
    assert (tmp_path / "config.txt").read_text(encoding="utf-8") == "MODE=prod\n"


def test_e2e_rejected_and_approved_deletion(tmp_path) -> None:
    """E2E: Rejected deletion preserves file; approved deletion removes file and passes verification."""
    victim = tmp_path / "temp_notes.txt"
    victim.write_text("keep until approved", encoding="utf-8")

    # 1. Rejection preserves original file
    settings = Settings(
        workspace_root=tmp_path,
        gemini_api_key="AIzaMockKey123456789012345",
        require_approval_for_risky_ops=True,
    )
    reject_client = _FakeGenAIClient(
        [
            _plan_resp("Delete temp_notes.txt", ["Delete file"]),
            _tool_resp("delete_file", {"path": "temp_notes.txt"}),
        ]
    )
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path), require_approval_for_risky_ops=True)
    orchestrator = AgentOrchestrator(
        settings=settings,
        tool_registry=create_default_tool_registry(policy),
        security_policy=policy,
        planner=GeminiPlanner(settings=settings, client=reject_client),
    )
    paused = orchestrator.start_session("Delete temp_notes.txt")
    assert paused.status == AgentState.AWAITING_APPROVAL
    assert victim.exists()

    rejected = orchestrator.resume_session(
        paused,
        approval_id=paused.pending_approval["approval_id"],
        decision="reject",
        reason="Not ready to delete",
    )
    assert rejected.status == AgentState.FAILED
    assert rejected.verified is False
    assert victim.read_text(encoding="utf-8") == "keep until approved"

    # 2. Approval deletes file and verifies absence on disk
    approve_client = _FakeGenAIClient(
        [
            _plan_resp("Delete temp_notes.txt", ["Delete file"]),
            _tool_resp("delete_file", {"path": "temp_notes.txt"}),
            _text_resp("Deleted temp_notes.txt."),
        ]
    )
    orchestrator_ok = AgentOrchestrator(
        settings=settings,
        tool_registry=create_default_tool_registry(policy),
        security_policy=policy,
        planner=GeminiPlanner(settings=settings, client=approve_client),
    )
    paused2 = orchestrator_ok.start_session("Delete temp_notes.txt")
    completed = orchestrator_ok.resume_session(
        paused2,
        approval_id=paused2.pending_approval["approval_id"],
        decision="approve",
    )
    assert completed.status == AgentState.COMPLETED
    assert completed.verified is True
    assert not victim.exists()


def test_e2e_path_traversal_rejection_leaves_outside_intact(tmp_path) -> None:
    """E2E: Path traversal attempt is rejected by WorkspaceGuard without touching outside files."""
    outside = tmp_path.parent / f"outside_{tmp_path.name}.txt"
    outside.write_text("original-outside", encoding="utf-8")

    try:
        settings = Settings(
            workspace_root=tmp_path,
            gemini_api_key="AIzaMockKey123456789012345",
            max_retries=0,
        )
        client = _FakeGenAIClient(
            [
                _plan_resp("Read outside file", ["Attempt traversal"]),
                _tool_resp("edit_file", {"path": f"../{outside.name}", "target": "original", "replacement": "hacked"}),
            ]
        )
        app = create_app(settings)
        app.state.planner_factory = lambda s: GeminiPlanner(settings=s, client=client)
        api = TestClient(app)

        res = api.post("/api/v1/agent/run", json={"objective": "Modify external file"})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == AgentState.FAILED
        assert body["verified"] is False
        assert any(
            e["details"].get("error_code") == "WORKSPACE_BOUNDARY_VIOLATION"
            for e in body["execution_log"]
        )
        assert outside.read_text(encoding="utf-8") == "original-outside"
    finally:
        outside.unlink(missing_ok=True)


def test_e2e_gemini_api_failure_handling(tmp_path) -> None:
    """E2E: Exhausted Gemini API failures produce clean FAILED result without leaking secrets."""
    secret = "AIzaE2ESecretFailureKey1234567890"
    settings = Settings(workspace_root=tmp_path, gemini_api_key=secret, max_retries=1)
    client = _FakeGenAIClient(
        [
            RuntimeError(f"503 Service Unavailable ?key={secret}"),
            RuntimeError(f"503 Service Unavailable ?key={secret}"),
        ]
    )
    app = create_app(settings)
    app.state.planner_factory = lambda s: GeminiPlanner(settings=s, client=client)
    api = TestClient(app)

    res = api.post("/api/v1/agent/run", json={"objective": "Inspect workspace"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == AgentState.FAILED
    assert body["verified"] is False
    assert secret not in res.text


def test_disk_verification_catches_tampered_content_and_failed_deletion(tmp_path) -> None:
    """WorkspaceFileVerifier fails when created content differs (same byte length) or delete failed."""
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))

    # Same byte count (5 bytes) as 'hello', but wrong content -> SHA-256 mismatch!
    (tmp_path / "tampered.txt").write_text("world", encoding="utf-8")
    (tmp_path / "still_here.txt").write_text("undead", encoding="utf-8")

    import hashlib

    result = WorkspaceFileVerifier(
        security_policy=policy,
        expectations=[
            FileExpectation(
                path="tampered.txt",
                action="create_file",
                expected_min_bytes=5,
                expected_sha256=hashlib.sha256(b"hello").hexdigest(),
            ),
            FileExpectation(path="still_here.txt", action="delete_file"),
        ],
    ).verify()

    assert result.status == VerificationStatus.FAILED
    assert len(result.evidence) == 2
    assert any("does not match created content" in item for item in result.evidence)
    assert any("still exists" in item for item in result.evidence)
