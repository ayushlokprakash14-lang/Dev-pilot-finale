"""Vercel deployment, Postgres storage, serverless stepping, and security tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agent.llm import (
    AgentPlanner,
    ExecutionPlan,
    PlannedToolCall,
    PlannerTurn,
)
from app.agent.orchestrator import AgentOrchestrator
from app.agent.session import RunManager
from app.agent.store import SQLiteRunStore
from app.config import Settings
from app.main import app as default_vercel_app
from app.main import create_app
from app.models.errors import DevPilotError, SecurityViolationError, WorkspaceBoundaryError
from app.security.policy import (
    SecurityPolicy,
    VirtualWorkspaceGuard,
    redact_secrets,
    validate_virtual_workspace_id,
)
from app.storage.postgres_store import PostgresRunStore
from app.storage.workspace_backend import PostgresWorkspaceBackend
from app.tools.workspace import create_default_tool_registry


ROOT_DIR = Path(__file__).resolve().parents[1]


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None, rowcount: int = 0) -> None:
        self._rows = list(rows or [])
        self.rowcount = rowcount

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class FakePsycopgConnection:
    """Minimal in-memory fake psycopg dict_row connection for PostgresRunStore tests."""

    def __init__(self, db_state: dict[str, Any] | None = None) -> None:
        self.state = (
            db_state
            if db_state is not None
            else {
                "runs": {},
                "approval_tokens": {},
                "workspaces": {},
                "workspace_settings": {},
                "workspace_files": {},
            }
        )
        self.closed = False

    def __enter__(self) -> FakePsycopgConnection:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.closed = True

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        sql = " ".join(query.strip().split())
        upper = sql.upper()

        if upper == "SELECT 1":
            return _FakeCursor([{"?column?": 1}], rowcount=1)
        if (
            upper.startswith("CREATE TABLE")
            or upper.startswith("CREATE INDEX")
            or upper.startswith("ALTER TABLE")
        ):
            return _FakeCursor([], rowcount=0)

        # Workspaces
        if upper.startswith("SELECT WORKSPACE_ID FROM WORKSPACES"):
            row = self.state["workspaces"].get(params[0])
            return _FakeCursor([{"workspace_id": row["workspace_id"]}] if row else [])
        if upper.startswith("INSERT INTO WORKSPACES"):
            wid, display_path, ts = params[0], params[1], params[2]
            self.state["workspaces"].setdefault(
                wid, {"workspace_id": wid, "display_path": display_path, "created_at": ts}
            )
            return _FakeCursor([], rowcount=1)

        # Workspace settings
        if upper.startswith("SELECT ACTIVE_WORKSPACE_ID FROM WORKSPACE_SETTINGS"):
            row = self.state["workspace_settings"].get("global")
            return _FakeCursor([dict(row)] if row else [])
        if upper.startswith("INSERT INTO WORKSPACE_SETTINGS"):
            wid, updated_at = params[0], params[1]
            if "DO NOTHING" in upper:
                self.state["workspace_settings"].setdefault(
                    "global",
                    {"scope": "global", "active_workspace_id": wid, "updated_at": updated_at},
                )
            else:
                self.state["workspace_settings"]["global"] = {
                    "scope": "global",
                    "active_workspace_id": wid,
                    "updated_at": updated_at,
                }
            return _FakeCursor([], rowcount=1)

        # Workspace files
        if upper.startswith("SELECT PATH, SIZE_BYTES, SHA256, REVISION, UPDATED_AT FROM WORKSPACE_FILES"):
            wid = params[0]
            rows = sorted(
                (dict(v) for (w, _), v in self.state["workspace_files"].items() if w == wid),
                key=lambda r: r["path"].lower(),
            )
            return _FakeCursor(rows)
        if upper.startswith("SELECT PATH, CONTENT, SIZE_BYTES, SHA256, REVISION, UPDATED_AT FROM WORKSPACE_FILES"):
            wid, rel_path = params
            row = self.state["workspace_files"].get((wid, rel_path))
            return _FakeCursor([dict(row)] if row else [])
        if upper.startswith("INSERT INTO WORKSPACE_FILES"):
            wid, rel_path, content, size_bytes, sha256, ts = params
            existing = self.state["workspace_files"].get((wid, rel_path))
            if existing and "DO NOTHING" in upper:
                return _FakeCursor([], rowcount=0)
            rev = (existing["revision"] + 1) if existing else 1
            self.state["workspace_files"][(wid, rel_path)] = {
                "workspace_id": wid,
                "path": rel_path,
                "content": content,
                "size_bytes": size_bytes,
                "sha256": sha256,
                "revision": rev,
                "updated_at": ts,
            }
            return _FakeCursor([], rowcount=1)
        if upper.startswith("DELETE FROM WORKSPACE_FILES"):
            wid, rel_path = params
            existed = self.state["workspace_files"].pop((wid, rel_path), None) is not None
            return _FakeCursor([], rowcount=1 if existed else 0)

        # Runs
        if upper.startswith("INSERT INTO RUNS"):
            keys = (
                "run_id",
                "objective",
                "workspace_root",
                "status",
                "plan_json",
                "final_summary",
                "steps_executed",
                "retries_used",
                "planning_failures",
                "max_steps",
                "max_retries",
                "max_consecutive_planning_failures",
                "execution_log_json",
                "modified_files_json",
                "verification_results_json",
                "verified",
                "pending_approval_json",
                "pending_call_json",
                "pending_remaining_calls_json",
                "pending_observations_json",
                "history_json",
                "file_expectations_json",
                "consumed_approval_ids_json",
                "completed_mutations_json",
                "context_json",
                "stop_reason",
                "error",
                "created_at",
                "updated_at",
            )
            row = dict(zip(keys, params, strict=True))
            existing = self.state["runs"].get(row["run_id"])
            row["lease_owner"] = existing.get("lease_owner") if existing else None
            row["lease_expires_at"] = existing.get("lease_expires_at") if existing else None
            self.state["runs"][row["run_id"]] = row
            return _FakeCursor([], rowcount=1)

        if upper.startswith("SELECT * FROM RUNS WHERE RUN_ID"):
            row = self.state["runs"].get(params[0])
            return _FakeCursor([dict(row)] if row else [])

        if upper.startswith("SELECT RUN_ID FROM RUNS WHERE STATUS IN"):
            statuses = set(params)
            rows = [{"run_id": r["run_id"]} for r in self.state["runs"].values() if r["status"] in statuses]
            return _FakeCursor(rows)

        if upper.startswith("SELECT * FROM RUNS ORDER BY"):
            limit = int(params[0])
            rows = sorted(
                self.state["runs"].values(),
                key=lambda r: r["created_at"],
                reverse=True,
            )[:limit]
            return _FakeCursor([dict(r) for r in rows])

        if upper.startswith("UPDATE RUNS SET LEASE_OWNER = %S, LEASE_EXPIRES_AT = %S"):
            owner, expires_at, run_id, *rest = params
            claimable = set(rest[:-1])
            now = rest[-1]
            row = self.state["runs"].get(run_id)
            if row is None or row["status"] not in claimable:
                return _FakeCursor([], rowcount=0)
            cur_exp = row.get("lease_expires_at")
            if cur_exp is None or cur_exp < now:
                row["lease_owner"] = owner
                row["lease_expires_at"] = expires_at
                return _FakeCursor([], rowcount=1)
            return _FakeCursor([], rowcount=0)

        if upper.startswith("UPDATE RUNS SET LEASE_OWNER = NULL"):
            if "AND LEASE_OWNER = %S" in upper:
                run_id, owner = params
                row = self.state["runs"].get(run_id)
                if row and row.get("lease_owner") == owner:
                    row["lease_owner"] = None
                    row["lease_expires_at"] = None
                    return _FakeCursor([], rowcount=1)
                return _FakeCursor([], rowcount=0)
            run_id = params[0]
            row = self.state["runs"].get(run_id)
            if row:
                row["lease_owner"] = None
                row["lease_expires_at"] = None
                return _FakeCursor([], rowcount=1)
            return _FakeCursor([], rowcount=0)

        # Approval tokens
        if upper.startswith("INSERT INTO APPROVAL_TOKENS"):
            approval_id, run_id, tool_name, risk_level, arguments_json, created_at = params
            self.state["approval_tokens"].setdefault(
                approval_id,
                {
                    "approval_id": approval_id,
                    "run_id": run_id,
                    "tool_name": tool_name,
                    "risk_level": risk_level,
                    "arguments_json": arguments_json,
                    "status": "pending",
                    "decision_reason": None,
                    "created_at": created_at,
                    "decided_at": None,
                },
            )
            return _FakeCursor([], rowcount=1)

        if upper.startswith("SELECT * FROM APPROVAL_TOKENS WHERE APPROVAL_ID"):
            row = self.state["approval_tokens"].get(params[0])
            return _FakeCursor([dict(row)] if row else [])

        if upper.startswith("UPDATE APPROVAL_TOKENS SET STATUS = 'REJECTED'") and "WHERE RUN_ID = %S" in upper:
            reason, decided_at, run_id = params
            count = 0
            for row in self.state["approval_tokens"].values():
                if row["run_id"] == run_id and row["status"] == "pending":
                    row["status"] = "rejected"
                    row["decision_reason"] = reason
                    row["decided_at"] = decided_at
                    count += 1
            return _FakeCursor([], rowcount=count)

        if upper.startswith("UPDATE APPROVAL_TOKENS SET STATUS"):
            new_status, reason, decided_at, approval_id, run_id = params
            row = self.state["approval_tokens"].get(approval_id)
            if row and row["run_id"] == run_id and row["status"] == "pending":
                row["status"] = new_status
                row["decision_reason"] = reason
                row["decided_at"] = decided_at
                return _FakeCursor([], rowcount=1)
            return _FakeCursor([], rowcount=0)

        raise NotImplementedError(f"FakePsycopgConnection unhandled SQL: {sql}")


class _SequencePlanner(AgentPlanner):
    """Minimal scripted planner supporting one turn per Gemini call."""

    def __init__(self, turns: list[PlannerTurn], plan_steps: list[str] | None = None) -> None:
        self._turns = list(turns)
        self._plan_steps = plan_steps or ["Execute requested workspace actions"]
        self.calls = 0

    def create_plan(self, *, objective: str, tools: list[Any], workspace_context: str | None = None) -> ExecutionPlan:
        return ExecutionPlan(
            summary=f"Plan for: {objective}",
            steps=list(self._plan_steps),
            expected_outcomes=[objective],
        )

    def next_turn(self, **kwargs: Any) -> PlannerTurn:
        if self.calls >= len(self._turns):
            return PlannerTurn(
                reasoning_summary="Completed scripted plan.",
                is_complete=True,
                final_answer="Finished.",
            )
        turn = self._turns[self.calls]
        self.calls += 1
        return turn


def test_vercel_packaging_files_and_module_entrypoint() -> None:
    """Verify Vercel configuration, lean runtime requirements, and FastAPI entrypoint export."""
    vercel_json = json.loads((ROOT_DIR / "vercel.json").read_text(encoding="utf-8"))
    assert "functions" in vercel_json
    assert vercel_json["functions"]["app/main.py"]["maxDuration"] == 300
    assert (ROOT_DIR / ".python-version").read_text(encoding="utf-8").strip().startswith("3.12")

    req_lines = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "fastapi" in req_lines
    assert "psycopg" in req_lines
    assert "google-genai" in req_lines
    assert "pytest" not in req_lines
    assert "playwright" not in req_lines

    req_dev = (ROOT_DIR / "requirements-dev.txt").read_text(encoding="utf-8").lower()
    assert "-r requirements.txt" in req_dev
    assert "pytest" in req_dev
    assert "playwright" in req_dev

    vercelignore = (ROOT_DIR / ".vercelignore").read_text(encoding="utf-8")
    for ignored in (".venv/", "tests/", "agent_challenge/", ".env"):
        assert ignored in vercelignore

    assert default_vercel_app.title == "DevPilot"


def test_vercel_cold_start_ephemeral_tmp_fallback_never_writes_to_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify VERCEL=1 without Postgres cleanly boots into isolated /tmp fallback storage."""
    import tempfile

    fake_tmp = tmp_path / "vercel_tmp"
    fake_tmp.mkdir()
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setattr(tempfile, "tempdir", str(fake_tmp))
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("DEVPILOT_DATABASE_URL", raising=False)
    monkeypatch.delenv("DEVPILOT_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("DEVPILOT_RUN_DB_PATH", raising=False)
    monkeypatch.delenv("DEVPILOT_WORKSPACE_CONFIG_PATH", raising=False)

    settings = Settings(_env_file=None)
    assert settings.is_vercel is True
    assert settings.resolved_storage_backend == "local"
    assert settings.resolved_execution_mode == "serverless"
    assert fake_tmp.resolve() in settings.workspace_root.resolve().parents
    assert fake_tmp.resolve() in settings.resolved_run_db_path.resolve().parents

    application = create_app(settings)
    with TestClient(application) as client:
        assert client.get("/health").status_code == 200

        home = client.get("/")
        assert home.status_code == 200
        assert "DevPilot" in home.text

        assert client.get("/static/app.js").status_code == 200

        info = client.get("/api/v1/system/info").json()
        assert info["storage_backend"] == "ephemeral_tmp"
        assert info["execution_mode"] == "serverless"
        assert info["storage_durable"] is False
        assert info["database_configured"] is False
        assert info["database_connected"] is False
        assert info["auth_required"] is False

        files = client.get("/api/v1/workspace/files").json()
        assert "README.md" in [e["path"] for e in files["entries"]]


def test_cloud_env_autodetection_and_database_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POSTGRES_URL auto-enables postgres+serverless and redacts DB credentials."""
    secret_dsn = "postgresql://user:SuperSecretPass99@db.example.com:5432/deskpilot?sslmode=require"
    monkeypatch.setenv("POSTGRES_URL", secret_dsn)
    monkeypatch.setenv("DEVPILOT_API_AUTH_TOKEN", "api-secret-token-42")
    monkeypatch.delenv("DEVPILOT_DATABASE_URL", raising=False)

    settings = Settings(_env_file=None, gemini_api_key="AIzaFakeKey00700000000000000000")
    assert settings.is_database_configured is True
    assert settings.resolved_storage_backend == "postgres"
    assert settings.resolved_execution_mode == "serverless"

    secrets = settings.secret_values
    assert secret_dsn in secrets
    assert "SuperSecretPass99" in secrets
    assert "api-secret-token-42" in secrets
    assert "AIzaFakeKey00700000000000000000" in secrets

    redacted = redact_secrets(
        f"Failed connecting to {secret_dsn} (pwd=SuperSecretPass99) using AIzaFakeKey00700000000000000000 and token api-secret-token-42",
        extra_secrets=secrets,
    )
    assert "SuperSecretPass99" not in redacted
    assert "AIzaFakeKey00700000000000000000" not in redacted
    assert "api-secret-token-42" not in redacted


def test_virtual_workspace_guard_preserves_security_boundaries() -> None:
    """Verify traversal, protected paths, ADS streams, and workspace IDs fail safely."""
    guard = VirtualWorkspaceGuard("project-alpha")
    policy = SecurityPolicy(workspace_guard=guard)
    assert policy.validate_virtual_path("./docs/readme.md") == "docs/readme.md"

    for dangerous in (
        "../secret.txt",
        "a/../../b.txt",
        "/etc/passwd",
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        ".env",
        ".env.production",
        "sub/.env.local",
        ".git/config",
        ".devpilot/runs.db",
        "notes.txt:ads_stream",
        "bad\x00file.txt",
    ):
        with pytest.raises(SecurityViolationError):
            policy.validate_virtual_path(dangerous)

    with pytest.raises(WorkspaceBoundaryError):
        guard.resolve_virtual_relative("../escape.txt")

    assert validate_virtual_workspace_id("Team_Alpha-01") == "Team_Alpha-01"
    for bad_ws in ("", "../other", "has space", ".hidden", "C:/temp", "a/b"):
        with pytest.raises(DevPilotError):
            validate_virtual_workspace_id(bad_ws)


def test_api_auth_token_protects_api_endpoints_without_blocking_ui(tmp_path: Path) -> None:
    """Verify DEVPILOT_API_AUTH_TOKEN enforces auth on operational /api/* while /health and / stay open."""
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = Settings(
        _env_file=None,
        workspace_root=str(ws),
        run_db_path=str(tmp_path / "runs.db"),
        workspace_config_path=str(tmp_path / "ws.json"),
        api_auth_token="secret-bearer-token-xyz",
    )
    application = create_app(settings)

    with TestClient(application) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200
        info = client.get("/api/v1/system/info")
        assert info.status_code == 200
        assert info.json()["auth_required"] is True

        for protected_get in ("/api/v1/workspace", "/api/v1/workspace/files", "/api/v1/agent/runs"):
            unauth = client.get(protected_get)
            assert unauth.status_code == 401
            assert unauth.json()["error"]["code"] == "UNAUTHORIZED"
            assert "secret-bearer-token-xyz" not in unauth.text

        unauth_post = client.post("/api/v1/agent/runs", json={"objective": "Create a.txt"})
        assert unauth_post.status_code == 401

        wrong = client.get(
            "/api/v1/workspace",
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert wrong.status_code == 401

        ok_header = client.get(
            "/api/v1/workspace",
            headers={"X-DevPilot-Token": "secret-bearer-token-xyz"},
        )
        assert ok_header.status_code == 200

        ok_bearer = client.get(
            "/api/v1/workspace/files",
            headers={"Authorization": "Bearer secret-bearer-token-xyz"},
        )
        assert ok_bearer.status_code == 200


def test_serverless_step_execution_and_approval_across_independent_instances(
    tmp_path: Path,
) -> None:
    """Verify serverless /step and approval survive separate cold instances using shared DB."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "obsolete.txt").write_text("old content", encoding="utf-8")
    db_path = tmp_path / "shared_runs.db"
    ws_cfg = tmp_path / "workspace.json"

    settings_1 = Settings(
        _env_file=None,
        workspace_root=str(ws),
        run_db_path=str(db_path),
        workspace_config_path=str(ws_cfg),
        gemini_api_key="fake-test-key",
        execution_mode="serverless",
    )
    planner_1 = _SequencePlanner(
        turns=[
            PlannerTurn(
                reasoning_summary="Create summary.md",
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "summary.md", "content": "Generated report"},
                    )
                ],
            ),
        ],
        plan_steps=["Create summary.md", "Delete obsolete.txt"],
    )
    app_1 = create_app(settings_1)
    app_1.state.planner_factory = lambda _settings: planner_1

    with TestClient(app_1) as client_1:
        started = client_1.post(
            "/api/v1/agent/runs",
            json={"objective": "Create summary.md and delete obsolete.txt"},
        )
        assert started.status_code == 202
        run_id = started.json()["run_id"]
        assert started.json()["status"] == "pending"

        # Step 1 plans, Step 2 creates summary.md
        plan_step = client_1.post(f"/api/v1/agent/runs/{run_id}/step")
        assert plan_step.status_code == 200
        assert plan_step.json()["status"] == "executing"
        assert plan_step.json()["plan"] is not None

        step_1 = client_1.post(f"/api/v1/agent/runs/{run_id}/step")
        assert step_1.status_code == 200
        assert (ws / "summary.md").read_text(encoding="utf-8") == "Generated report"

    settings_2 = Settings(
        _env_file=None,
        workspace_root=str(ws),
        run_db_path=str(db_path),
        workspace_config_path=str(ws_cfg),
        gemini_api_key="fake-test-key",
        execution_mode="serverless",
    )
    planner_2 = _SequencePlanner(
        turns=[
            PlannerTurn(
                reasoning_summary="Delete obsolete.txt now",
                tool_calls=[
                    PlannedToolCall(
                        name="delete_file",
                        arguments={"path": "obsolete.txt"},
                    )
                ],
            ),
            PlannerTurn(
                reasoning_summary="All done",
                is_complete=True,
                final_answer="Created summary.md and deleted obsolete.txt.",
            ),
        ]
    )
    app_2 = create_app(settings_2)
    app_2.state.planner_factory = lambda _settings: planner_2

    with TestClient(app_2) as client_2:
        loaded = client_2.get(f"/api/v1/agent/runs/{run_id}").json()
        assert loaded["status"] in ("planning", "executing")

        step_2 = client_2.post(f"/api/v1/agent/runs/{run_id}/step")
        assert step_2.status_code == 200
        paused = step_2.json()
        assert paused["status"] == "awaiting_approval"
        assert (ws / "obsolete.txt").exists()
        approval_id = paused["pending_approval"]["approval_id"]

        approved = client_2.post(
            f"/api/v1/agent/runs/{run_id}/approval",
            json={"approval_id": approval_id, "decision": "approve"},
        )
        assert approved.status_code == 200
        assert not (ws / "obsolete.txt").exists()

        step_3 = client_2.post(f"/api/v1/agent/runs/{run_id}/step")
        assert step_3.status_code == 200
        final = step_3.json()
        assert final["status"] == "completed"
        assert final["verified"] is True


def test_serverless_lease_conflict_prevents_duplicate_step(tmp_path: Path) -> None:
    """Verify held DB run lease skips duplicate planner execution and unlocks cleanly after release."""
    ws = tmp_path / "ws"
    ws.mkdir()
    store = SQLiteRunStore(tmp_path / "runs.db")
    settings = Settings(
        _env_file=None,
        workspace_root=str(ws),
        run_db_path=str(tmp_path / "runs.db"),
        workspace_config_path=str(tmp_path / "ws.json"),
        gemini_api_key="fake-key",
        execution_mode="serverless",
    )
    planner = _SequencePlanner([])
    app_instance = create_app(settings)
    app_instance.state.planner_factory = lambda _settings: planner

    with TestClient(app_instance) as client:
        run_id = client.post("/api/v1/agent/runs", json={"objective": "Check files"}).json()["run_id"]
        assert store.acquire_run_lease(run_id, owner="other-worker", lease_seconds=60) is True
        held = client.post(f"/api/v1/agent/runs/{run_id}/step")
        assert held.status_code == 200
        assert held.json()["status"] == "pending"
        assert planner.calls == 0

        store.release_run_lease(run_id, owner="other-worker")
        advanced = client.post(f"/api/v1/agent/runs/{run_id}/step")
        assert advanced.status_code == 200
        assert advanced.json()["status"] == "executing"


def test_postgres_store_virtual_workspace_and_serverless_api_e2e() -> None:
    """Verify PostgresRunStore + PostgresWorkspaceBackend E2E through FastAPI app."""
    shared_db: dict[str, Any] = {
        "runs": {},
        "approval_tokens": {},
        "workspaces": {},
        "workspace_settings": {},
        "workspace_files": {},
    }
    store = PostgresRunStore(
        "postgresql://user:dbpass@db.local:5432/deskpilot",
        connection_factory=lambda: FakePsycopgConnection(shared_db),
    )
    settings = Settings(
        _env_file=None,
        database_url="postgresql://user:dbpass@db.local:5432/deskpilot",
        storage_backend="postgres",
        execution_mode="serverless",
        gemini_api_key="fake-key",
    )
    application = create_app(settings, run_store_override=store)
    planner = _SequencePlanner(
        turns=[
            PlannerTurn(
                reasoning_summary="Create phase6_demo/notes.txt",
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/notes.txt", "content": "Hello Postgres"},
                    )
                ],
            ),
            PlannerTurn(
                reasoning_summary="Done",
                is_complete=True,
                final_answer="Created phase6_demo/notes.txt.",
            ),
        ],
        plan_steps=["Create phase6_demo/notes.txt"],
    )
    application.state.planner_factory = lambda _settings: planner

    with TestClient(application) as client:
        info = client.get("/api/v1/system/info").json()
        assert info["storage_backend"] == "postgres"
        assert info["execution_mode"] == "serverless"
        assert info["storage_durable"] is True
        assert info["database_configured"] is True
        assert info["database_connected"] is True
        assert info["database_error"] is None

        default_files = client.get("/api/v1/workspace/files").json()
        assert "README.md" in [e["path"] for e in default_files["entries"]]

        switched = client.put("/api/v1/workspace", json={"workspace_root": "alpha-demo"})
        assert switched.status_code == 200
        assert switched.json()["workspace_root"] == "/workspaces/alpha-demo"

        started = client.post(
            "/api/v1/agent/runs",
            json={"objective": "Inside phase6_demo, create notes.txt."},
        )
        assert started.status_code == 202
        run_id = started.json()["run_id"]
        assert started.json()["workspace_root"] == "/workspaces/alpha-demo"

        # Step 1: plan, Step 2: create_file, Step 3: complete + verify
        client.post(f"/api/v1/agent/runs/{run_id}/step")
        client.post(f"/api/v1/agent/runs/{run_id}/step")
        final = client.post(f"/api/v1/agent/runs/{run_id}/step").json()
        assert final["status"] == "completed"
        assert final["verified"] is True

        content = client.get("/api/v1/workspace/file", params={"path": "phase6_demo/notes.txt"}).json()
        assert "Hello Postgres" in content["content"]

        # Switch back to 'default' and confirm workspace isolation
        client.put("/api/v1/workspace", json={"workspace_root": "default"})
        default_files_after = client.get("/api/v1/workspace/files").json()
        assert "phase6_demo/notes.txt" not in [e["path"] for e in default_files_after["entries"]]



def test_postgres_unavailable_reports_diagnostics_without_faking_storage() -> None:
    """Verify unreachable Neon/Postgres fails operational routes with 503 and redacts passwords."""
    def _failing_conn() -> Any:
        raise RuntimeError(
            "connection failed: password authentication failed for npg_LiveSecret77"
        )

    store = PostgresRunStore(
        "postgresql://neondb_owner:npg_LiveSecret77@ep-cool-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require",
        connection_factory=_failing_conn,
    )
    settings = Settings(
        _env_file=None,
        database_url="postgresql://neondb_owner:npg_LiveSecret77@ep-cool-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require",
        storage_backend="postgres",
        execution_mode="serverless",
        gemini_api_key="fake-key",
    )
    application = create_app(settings, run_store_override=store)

    with TestClient(application) as client:
        info_resp = client.get("/api/v1/system/info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert info["database_configured"] is True
        assert info["database_connected"] is False
        assert info["storage_durable"] is False
        assert info["database_error"]
        assert "npg_LiveSecret77" not in info_resp.text

        files_resp = client.get("/api/v1/workspace/files")
        assert files_resp.status_code == 503
        assert files_resp.json()["error"]["code"] == "DATABASE_UNAVAILABLE"
        assert "npg_LiveSecret77" not in files_resp.text

        runs_resp = client.post("/api/v1/agent/runs", json={"objective": "Create a.txt"})
        assert runs_resp.status_code == 503
        assert runs_resp.json()["error"]["code"] == "DATABASE_UNAVAILABLE"
        assert "npg_LiveSecret77" not in runs_resp.text



def test_serverless_cancel_run_revokes_pending_approval_and_prevents_resume() -> None:
    """Verify POST /cancel halts awaiting-approval Postgres runs and revokes pending tokens."""
    shared_db: dict[str, Any] = {
        "runs": {},
        "approval_tokens": {},
        "workspaces": {},
        "workspace_settings": {},
        "workspace_files": {},
    }
    store = PostgresRunStore(
        "postgresql://user:dbpass@db.local:5432/devpilot",
        connection_factory=lambda: FakePsycopgConnection(shared_db),
    )
    store.set_active_workspace_id("default")
    backend = PostgresWorkspaceBackend(
        run_store=store,
        workspace_id="default",
        security_policy=SecurityPolicy(workspace_guard=VirtualWorkspaceGuard("default")),
    )
    backend.create_file("stale.txt", content="temp")

    settings = Settings(
        _env_file=None,
        database_url="postgresql://user:dbpass@db.local:5432/devpilot",
        storage_backend="postgres",
        execution_mode="serverless",
        gemini_api_key="fake-key",
    )
    application = create_app(settings, run_store_override=store)
    application.state.planner_factory = lambda _s: _SequencePlanner(
        turns=[
            PlannerTurn(
                reasoning_summary="Delete stale.txt",
                tool_calls=[PlannedToolCall(name="delete_file", arguments={"path": "stale.txt"})],
            )
        ],
        plan_steps=["Delete stale.txt"],
    )

    with TestClient(application) as client:
        run_id = client.post(
            "/api/v1/agent/runs",
            json={"objective": "Delete stale.txt"},
        ).json()["run_id"]
        client.post(f"/api/v1/agent/runs/{run_id}/step")  # plan
        paused = client.post(f"/api/v1/agent/runs/{run_id}/step").json()  # awaiting_approval
        assert paused["status"] == "awaiting_approval"
        approval_id = paused["pending_approval"]["approval_id"]

        cancelled = client.post(f"/api/v1/agent/runs/{run_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "interrupted"

        # Old approval token cannot be replayed after cancellation
        replay = client.post(
            f"/api/v1/agent/runs/{run_id}/approval",
            json={"approval_id": approval_id, "decision": "approve"},
        )
        assert replay.status_code == 409
        assert backend.read_verified_file("stale.txt")[0] == "temp"

        # Subsequent /step stays terminal interrupted
        after_step = client.post(f"/api/v1/agent/runs/{run_id}/step").json()
        assert after_step["status"] == "interrupted"


def test_vercel_host_switch_blocked_auth_path_masking_and_rate_limiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Vercel host workspace switch lock, unauthenticated path masking, and 429 limit."""
    import tempfile

    fake_tmp = tmp_path / "vercel_tmp"
    fake_tmp.mkdir()
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setattr(tempfile, "tempdir", str(fake_tmp))
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("DEVPILOT_DATABASE_URL", raising=False)

    settings = Settings(
        _env_file=None,
        api_auth_token="vercel-auth-secret-99",
        rate_limit_requests_per_minute=2,
        gemini_api_key="fake-key",
    )
    application = create_app(settings)
    application.state.planner_factory = lambda _s: _SequencePlanner([])

    with TestClient(application) as client:
        # Unauthenticated /api/v1/system/info hides host local path when auth is enabled
        unauth_info = client.get("/api/v1/system/info").json()
        assert unauth_info["workspace_root"] == "<authentication required>"
        assert str(fake_tmp) not in str(unauth_info)

        # Authenticated PUT /api/v1/workspace blocked in Vercel ephemeral /tmp mode
        blocked = client.put(
            "/api/v1/workspace",
            json={"workspace_root": str(other_dir)},
            headers={"X-DevPilot-Token": "vercel-auth-secret-99"},
        )
        assert blocked.status_code == 403
        assert blocked.json()["error"]["code"] == "SECURITY_VIOLATION"

        # Rate limit of 2 req/min enforces 429 on 3rd agent start request
        headers = {"X-DevPilot-Token": "vercel-auth-secret-99"}
        assert client.post("/api/v1/agent/runs", json={"objective": "One"}, headers=headers).status_code == 202
        assert client.post("/api/v1/agent/runs", json={"objective": "Two"}, headers=headers).status_code == 202
        limited = client.post("/api/v1/agent/runs", json={"objective": "Three"}, headers=headers)
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "RATE_LIMITED"



def test_postgres_serverless_list_files_to_planner_turn_preserves_thought_signature() -> None:
    """Verify full list_files -> tool observation -> subsequent planner_turn preserves thought_signature in Postgres."""
    from types import SimpleNamespace
    from google.genai import types
    from app.agent.llm import ExecutionPlan, GeminiPlanner

    sig_bytes = b"\x00\xab\xcdpostgres-list-files-signature\xef"
    shared_db: dict[str, Any] = {
        "runs": {},
        "approval_tokens": {},
        "workspaces": {},
        "workspace_settings": {},
        "workspace_files": {},
    }

    store_1 = PostgresRunStore(
        "postgresql://user:dbpass@db.local:5432/devpilot",
        connection_factory=lambda: FakePsycopgConnection(shared_db),
    )
    store_2 = PostgresRunStore(
        "postgresql://user:dbpass@db.local:5432/devpilot",
        connection_factory=lambda: FakePsycopgConnection(shared_db),
    )

    plan_resp = SimpleNamespace(
        parsed=ExecutionPlan(
            summary="Inspect files and create note.md",
            steps=["List workspace", "Create note.md"],
            expected_outcomes=["note.md"],
        ),
        candidates=[],
    )
    list_call_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(name="list_files", args={"directory": "."}),
                thought_signature=sig_bytes,
            )
        ],
    )
    turn1_resp = SimpleNamespace(
        candidates=[types.Candidate(content=list_call_content)],
        function_calls=[types.FunctionCall(name="list_files", args={"directory": "."})],
    )
    turn2_resp = SimpleNamespace(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name="create_file",
                                args={"path": "note.md", "content": "# Done\n"},
                            ),
                            thought_signature=b"\x01create-sig",
                        )
                    ],
                )
            )
        ],
        function_calls=[
            types.FunctionCall(
                name="create_file",
                args={"path": "note.md", "content": "# Done\n"},
            )
        ],
    )
    done_resp = SimpleNamespace(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Created note.md successfully.")],
                )
            )
        ],
        function_calls=[],
    )

    seen_turn2_contents: list[Any] = []

    def _make_app(run_store: PostgresRunStore, resp: Any, capture: bool = False) -> Any:
        cfg = Settings(
            _env_file=None,
            database_url="postgresql://user:dbpass@db.local:5432/devpilot",
            storage_backend="postgres",
            execution_mode="serverless",
            gemini_api_key="AIzaFakePostgresTestKey1234567890",
            gemini_retry_backoff_seconds=0.0,
        )
        application = create_app(cfg, run_store_override=run_store)

        class _SingleStepModels:
            def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
                if capture:
                    seen_turn2_contents.append(contents)
                return resp

        fake_client = SimpleNamespace(models=_SingleStepModels())
        application.state.planner_factory = lambda s: GeminiPlanner(settings=s, client=fake_client)
        return application

    # Instance 1 queues run and executes plan + list_files turn
    with TestClient(_make_app(store_1, plan_resp)) as c1:
        run_id = c1.post("/api/v1/agent/runs", json={"objective": "Create note.md"}).json()["run_id"]
        assert c1.post(f"/api/v1/agent/runs/{run_id}/step").status_code == 200
    with TestClient(_make_app(store_1, turn1_resp)) as c1_turn1:
        step1 = c1_turn1.post(f"/api/v1/agent/runs/{run_id}/step")
        assert step1.status_code == 200

    # Independent cold instance 2 reloads persisted Postgres history and invokes Turn 2
    with TestClient(_make_app(store_2, turn2_resp, capture=True)) as c2_turn2:
        step2 = c2_turn2.post(f"/api/v1/agent/runs/{run_id}/step")
        assert step2.status_code == 200

    # Finalize in cold instance 2
    with TestClient(_make_app(store_2, done_resp)) as c2_done:
        final = c2_done.post(f"/api/v1/agent/runs/{run_id}/step").json()
        assert final["status"] == "completed"
        assert final["verified"] is True

    assert len(seen_turn2_contents) == 1
    sent_contents = seen_turn2_contents[0]
    model_contents = [c for c in sent_contents if getattr(c, "role", None) == "model"]
    assert len(model_contents) == 1
    assert model_contents[0].parts[0].function_call.name == "list_files"
    assert model_contents[0].parts[0].thought_signature == sig_bytes


def test_postgres_serverless_create_file_then_read_file_preserves_signature_and_verifies(
    caplog,
) -> None:
    """Exact create_file -> functionResponse -> Postgres reload -> read_file -> verify sequence."""
    import base64
    from types import SimpleNamespace
    from google.genai import types
    from app.agent.llm import ExecutionPlan, GeminiPlanner, sdk_supports_thought_signatures

    assert sdk_supports_thought_signatures() is True
    sig_create = b"\x02create-desk-pilot-sig\x03"
    sig_read = b"\x04read-desk-pilot-sig\x05"
    expected_md = (
        "- Project: DeskPilot\n"
        "- Environment: Vercel Cloud\n"
        "- Test: Workspace file creation\n"
        "- Purpose: Verify agent execution and file persistence.\n"
    )
    objective = (
        "Create a file named DESKPILOT_TEST.md in the current workspace.\n\n"
        "Write the following information:\n"
        f"{expected_md}\n"
        "After creating the file, read it back and verify that all contents match the requested information.\n\n"
        "Do not modify or delete existing files."
    )

    shared_db: dict[str, Any] = {
        "runs": {},
        "approval_tokens": {},
        "workspaces": {},
        "workspace_settings": {},
        "workspace_files": {},
    }
    store_1 = PostgresRunStore(
        "postgresql://user:dbpass@db.local:5432/devpilot",
        connection_factory=lambda: FakePsycopgConnection(shared_db),
    )
    store_2 = PostgresRunStore(
        "postgresql://user:dbpass@db.local:5432/devpilot",
        connection_factory=lambda: FakePsycopgConnection(shared_db),
    )

    plan_resp = SimpleNamespace(
        parsed=ExecutionPlan(
            summary="Create DESKPILOT_TEST.md and verify its contents by reading it back.",
            steps=["Create DESKPILOT_TEST.md", "Read DESKPILOT_TEST.md"],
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
                                id="pg_fc_1",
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
                id="pg_fc_1",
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
                                id="pg_fc_2",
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
                id="pg_fc_2",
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
                    parts=[types.Part.from_text(text="DESKPILOT_TEST.md verified.")],
                )
            )
        ],
        function_calls=[],
    )

    captured_contents: list[Any] = []

    def _make_cold_app(run_store: PostgresRunStore, resp: Any) -> Any:
        cfg = Settings(
            _env_file=None,
            database_url="postgresql://user:dbpass@db.local:5432/devpilot",
            storage_backend="postgres",
            execution_mode="serverless",
            gemini_api_key="AIzaFakePgColdSecretKey1234567890",
            gemini_retry_backoff_seconds=0.0,
        )
        application = create_app(cfg, run_store_override=run_store)

        class _Models:
            def generate_content(self, *, model: str, contents: object, config: object = None) -> object:
                captured_contents.append(contents)
                return resp

        application.state.planner_factory = lambda s: GeminiPlanner(
            settings=s,
            client=SimpleNamespace(models=_Models()),
        )
        return application

    with caplog.at_level("INFO"):
        with TestClient(_make_cold_app(store_1, plan_resp)) as c_plan:
            run_id = c_plan.post("/api/v1/agent/runs", json={"objective": objective}).json()["run_id"]
            assert c_plan.post(f"/api/v1/agent/runs/{run_id}/step").json()["status"] == "executing"

        with TestClient(_make_cold_app(store_1, create_resp)) as c_create:
            assert c_create.post(f"/api/v1/agent/runs/{run_id}/step").json()["status"] == "executing"

        with TestClient(_make_cold_app(store_2, read_resp)) as c_read:
            assert c_read.post(f"/api/v1/agent/runs/{run_id}/step").json()["status"] == "executing"

        with TestClient(_make_cold_app(store_2, done_resp)) as c_done:
            final = c_done.post(f"/api/v1/agent/runs/{run_id}/step").json()
            assert final["status"] == "completed"
            assert final["verified"] is True

        with TestClient(_make_cold_app(store_2, done_resp)) as c_check:
            file_resp = c_check.get("/api/v1/workspace/file", params={"path": "DESKPILOT_TEST.md"})
            assert file_resp.status_code == 200
            assert file_resp.json()["content"] == expected_md.rstrip("\n")

    # Verify turn after create_file reload and final turn preserve exact signatures and paired IDs
    turn_after_create = captured_contents[2]
    assert turn_after_create[1].parts[0].function_call.name == "create_file"
    assert turn_after_create[1].parts[0].thought_signature == sig_create
    assert turn_after_create[2].parts[0].function_response.name == "create_file"
    assert turn_after_create[2].parts[0].function_response.id == "pg_fc_1"

    turn_after_read = captured_contents[3]
    assert turn_after_read[3].parts[0].function_call.name == "read_file"
    assert turn_after_read[3].parts[0].thought_signature == sig_read
    assert turn_after_read[4].parts[0].function_response.name == "read_file"
    assert turn_after_read[4].parts[0].function_response.id == "pg_fc_2"

    assert "Stage C persisted conversation history (postgres)" in caplog.text
    assert "Stage D loaded conversation history (postgres)" in caplog.text
    assert "Stage E outbound Gemini request" in caplog.text
    assert "AIzaFakePgColdSecretKey1234567890" not in caplog.text
    assert base64.b64encode(sig_create).decode("ascii") not in caplog.text
    assert base64.b64encode(sig_read).decode("ascii") not in caplog.text


def test_requirements_pin_thought_signature_compatible_google_genai() -> None:
    """Verify requirements.txt pins google-genai >=1.75.0 so Vercel cannot install legacy 1.x builds."""
    from app.agent.llm import sdk_supports_thought_signatures

    req_text = Path("requirements.txt").read_text(encoding="utf-8")
    assert "google-genai>=1.75.0,<2.0.0" in req_text
    assert sdk_supports_thought_signatures() is True
