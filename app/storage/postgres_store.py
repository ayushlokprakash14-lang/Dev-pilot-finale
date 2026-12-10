"""PostgreSQL-backed durable run, approval, workspace config, and virtual file store."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import threading
from typing import TYPE_CHECKING, Any, Iterator, Literal
from urllib.parse import unquote, urlparse

from app.models.errors import DevPilotError
from app.security.policy import redact_secrets

if TYPE_CHECKING:
    from app.agent.orchestrator import AgentRunResult, AgentSession, AgentState

_DEFAULT_WORKSPACE_ID = "default"
_DEFAULT_README_CONTENT = (
    "# DevPilot Cloud Workspace\n\n"
    "Files inside `/workspaces/default` are persisted cleanly in Postgres across "
    "serverless invocations.\nUse the console to inspect, create, edit, or delete files.\n"
)


def normalize_postgres_url(url: str) -> str:
    """Normalize Heroku/Vercel-style postgres:// URIs for Psycopg 3."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return f"postgresql://{cleaned[len('postgres://') :]}"
    return cleaned


def _extract_db_secrets(database_url: str) -> tuple[str, ...]:
    """Collect DB URI and password fragments for secret redaction."""
    secrets: list[str] = []
    cleaned = database_url.strip()
    if cleaned:
        secrets.append(cleaned)
        try:
            parsed = urlparse(cleaned)
            if parsed.password:
                for pwd in (parsed.password, unquote(parsed.password)):
                    if pwd and len(pwd) >= 4 and pwd not in secrets:
                        secrets.append(pwd)
        except ValueError:
            pass
    return tuple(secrets)


class PostgresRunStore:
    """Thread-safe PostgreSQL store for serverless runs, approvals, and virtual workspaces."""

    def __init__(
        self,
        database_url: str,
        *,
        connection_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.database_url = normalize_postgres_url(database_url)
        self._db_secrets = _extract_db_secrets(self.database_url)
        self._connection_factory = connection_factory
        self._schema_lock = threading.Lock()
        self._schema_ready = False

    def _raw_connect(self) -> Any:
        try:
            if self._connection_factory is not None:
                return self._connection_factory()
            if not self.database_url.startswith("postgresql://"):
                raise DevPilotError(
                    "Invalid PostgreSQL connection URL scheme.",
                    error_code="DATABASE_UNAVAILABLE",
                    status_code=503,
                )
            import psycopg
            from psycopg.rows import dict_row

            # Disable prepared statements by default for Neon PgBouncer pooler compatibility.
            return psycopg.connect(
                self.database_url,
                connect_timeout=10,
                row_factory=dict_row,
                prepare_threshold=None,
            )
        except DevPilotError:
            raise
        except Exception as exc:
            safe = redact_secrets(str(exc), extra_secrets=self._db_secrets)
            raise DevPilotError(
                f"Unable to connect to PostgreSQL storage: {safe}",
                error_code="DATABASE_UNAVAILABLE",
                status_code=503,
            ) from exc

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        conn = self._raw_connect()
        try:
            yield conn
            conn.commit()
        except DevPilotError:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        except Exception as exc:
            try:
                conn.rollback()
            except Exception:
                pass
            if isinstance(exc, OSError) or type(exc).__module__.startswith("psycopg"):
                safe = redact_secrets(str(exc), extra_secrets=self._db_secrets)
                raise DevPilotError(
                    f"PostgreSQL storage operation failed: {safe}",
                    error_code="DATABASE_UNAVAILABLE",
                    status_code=503,
                ) from exc
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        objective TEXT NOT NULL,
                        workspace_root TEXT,
                        status TEXT NOT NULL,
                        plan_json TEXT,
                        final_summary TEXT,
                        steps_executed INTEGER NOT NULL DEFAULT 0,
                        retries_used INTEGER NOT NULL DEFAULT 0,
                        planning_failures INTEGER NOT NULL DEFAULT 0,
                        max_steps INTEGER NOT NULL,
                        max_retries INTEGER NOT NULL,
                        max_consecutive_planning_failures INTEGER NOT NULL,
                        execution_log_json TEXT NOT NULL DEFAULT '[]',
                        modified_files_json TEXT NOT NULL DEFAULT '[]',
                        verification_results_json TEXT NOT NULL DEFAULT '[]',
                        verified BOOLEAN NOT NULL DEFAULT FALSE,
                        pending_approval_json TEXT,
                        pending_call_json TEXT,
                        pending_remaining_calls_json TEXT NOT NULL DEFAULT '[]',
                        pending_observations_json TEXT NOT NULL DEFAULT '[]',
                        history_json TEXT NOT NULL DEFAULT '[]',
                        file_expectations_json TEXT NOT NULL DEFAULT '[]',
                        consumed_approval_ids_json TEXT NOT NULL DEFAULT '[]',
                        completed_mutations_json TEXT NOT NULL DEFAULT '[]',
                        context_json TEXT NOT NULL DEFAULT '{}',
                        stop_reason TEXT,
                        error TEXT,
                        lease_owner TEXT,
                        lease_expires_at TIMESTAMPTZ,
                        created_at TIMESTAMPTZ NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs (created_at DESC);"
                )
                conn.execute(
                    "ALTER TABLE runs ADD COLUMN IF NOT EXISTS lease_owner TEXT;"
                )
                conn.execute(
                    "ALTER TABLE runs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ;"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS approval_tokens (
                        approval_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
                        tool_name TEXT NOT NULL,
                        risk_level TEXT NOT NULL,
                        arguments_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        decision_reason TEXT,
                        created_at TIMESTAMPTZ NOT NULL,
                        decided_at TIMESTAMPTZ
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_approvals_run_id ON approval_tokens (run_id);"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS workspaces (
                        workspace_id TEXT PRIMARY KEY,
                        display_path TEXT NOT NULL UNIQUE,
                        created_at TIMESTAMPTZ NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS workspace_settings (
                        scope TEXT PRIMARY KEY,
                        active_workspace_id TEXT NOT NULL REFERENCES workspaces (workspace_id),
                        updated_at TIMESTAMPTZ NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS workspace_files (
                        workspace_id TEXT NOT NULL REFERENCES workspaces (workspace_id) ON DELETE CASCADE,
                        path TEXT NOT NULL,
                        content TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        sha256 TEXT NOT NULL,
                        revision INTEGER NOT NULL DEFAULT 1,
                        updated_at TIMESTAMPTZ NOT NULL,
                        PRIMARY KEY (workspace_id, path)
                    );
                    """
                )
                now = datetime.now(timezone.utc)
                existing_ws = conn.execute(
                    "SELECT workspace_id FROM workspaces WHERE workspace_id = %s",
                    (_DEFAULT_WORKSPACE_ID,),
                ).fetchone()
                if existing_ws is None:
                    conn.execute(
                        """
                        INSERT INTO workspaces (workspace_id, display_path, created_at)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (workspace_id) DO NOTHING
                        """,
                        (_DEFAULT_WORKSPACE_ID, "/workspaces/default", now),
                    )
                    default_bytes = _DEFAULT_README_CONTENT.encode("utf-8")
                    conn.execute(
                        """
                        INSERT INTO workspace_files (
                            workspace_id, path, content, size_bytes, sha256, revision, updated_at
                        ) VALUES (%s, %s, %s, %s, %s, 1, %s)
                        ON CONFLICT (workspace_id, path) DO NOTHING
                        """,
                        (
                            _DEFAULT_WORKSPACE_ID,
                            "README.md",
                            _DEFAULT_README_CONTENT,
                            len(default_bytes),
                            hashlib.sha256(default_bytes).hexdigest(),
                            now,
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO workspace_settings (scope, active_workspace_id, updated_at)
                    VALUES ('global', %s, %s)
                    ON CONFLICT (scope) DO NOTHING
                    """,
                    (_DEFAULT_WORKSPACE_ID, now),
                )
            self._schema_ready = True

    def probe_connection(self) -> tuple[bool, str | None]:
        """Verify live PostgreSQL/Neon connectivity and schema readiness cleanly."""
        try:
            self._ensure_schema()
            with self._connect() as conn:
                conn.execute("SELECT 1")
            return True, None
        except DevPilotError as exc:
            safe = redact_secrets(exc.message, extra_secrets=self._db_secrets)
            return False, safe
        except Exception as exc:
            safe = redact_secrets(str(exc), extra_secrets=self._db_secrets)
            return False, f"PostgreSQL connection error: {safe}"

    def save_session(
        self, session: AgentSession, *, extra_secrets: tuple[str, ...] = ()
    ) -> None:
        """Persist or update an AgentSession and pending approval token in Postgres."""
        from app.agent.orchestrator import AgentState
        from app.agent.store import serialize_session_fields

        self._ensure_schema()
        combined_secrets = (*extra_secrets, *self._db_secrets)
        fields = serialize_session_fields(session, extra_secrets=combined_secrets)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, objective, workspace_root, status, plan_json, final_summary,
                    steps_executed, retries_used, planning_failures,
                    max_steps, max_retries, max_consecutive_planning_failures,
                    execution_log_json, modified_files_json, verification_results_json,
                    verified, pending_approval_json, pending_call_json,
                    pending_remaining_calls_json, pending_observations_json,
                    history_json, file_expectations_json,
                    consumed_approval_ids_json, completed_mutations_json,
                    context_json, stop_reason, error, created_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (run_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    plan_json = EXCLUDED.plan_json,
                    final_summary = EXCLUDED.final_summary,
                    steps_executed = EXCLUDED.steps_executed,
                    retries_used = EXCLUDED.retries_used,
                    planning_failures = EXCLUDED.planning_failures,
                    max_steps = EXCLUDED.max_steps,
                    max_retries = EXCLUDED.max_retries,
                    max_consecutive_planning_failures = EXCLUDED.max_consecutive_planning_failures,
                    execution_log_json = EXCLUDED.execution_log_json,
                    modified_files_json = EXCLUDED.modified_files_json,
                    verification_results_json = EXCLUDED.verification_results_json,
                    verified = EXCLUDED.verified,
                    pending_approval_json = EXCLUDED.pending_approval_json,
                    pending_call_json = EXCLUDED.pending_call_json,
                    pending_remaining_calls_json = EXCLUDED.pending_remaining_calls_json,
                    pending_observations_json = EXCLUDED.pending_observations_json,
                    history_json = EXCLUDED.history_json,
                    file_expectations_json = EXCLUDED.file_expectations_json,
                    consumed_approval_ids_json = EXCLUDED.consumed_approval_ids_json,
                    completed_mutations_json = EXCLUDED.completed_mutations_json,
                    context_json = EXCLUDED.context_json,
                    stop_reason = EXCLUDED.stop_reason,
                    error = EXCLUDED.error,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    fields["run_id"],
                    fields["objective"],
                    fields["workspace_root"],
                    fields["status"],
                    fields["plan_json"],
                    fields["final_summary"],
                    fields["steps_executed"],
                    fields["retries_used"],
                    fields["planning_failures"],
                    fields["max_steps"],
                    fields["max_retries"],
                    fields["max_consecutive_planning_failures"],
                    fields["execution_log_json"],
                    fields["modified_files_json"],
                    fields["verification_results_json"],
                    fields["verified"],
                    fields["pending_approval_json"],
                    fields["pending_call_json"],
                    fields["pending_remaining_calls_json"],
                    fields["pending_observations_json"],
                    fields["history_json"],
                    fields["file_expectations_json"],
                    fields["consumed_approval_ids_json"],
                    fields["completed_mutations_json"],
                    fields["context_json"],
                    fields["stop_reason"],
                    fields["error"],
                    fields["created_at"],
                    fields["updated_at"],
                ),
            )
            if session.status == AgentState.AWAITING_APPROVAL and session.pending_approval:
                approval_id = session.pending_approval.get("approval_id")
                if isinstance(approval_id, str) and approval_id:
                    import json

                    conn.execute(
                        """
                        INSERT INTO approval_tokens (
                            approval_id, run_id, tool_name, risk_level,
                            arguments_json, status, created_at
                        ) VALUES (%s, %s, %s, %s, %s, 'pending', %s)
                        ON CONFLICT (approval_id) DO NOTHING
                        """,
                        (
                            approval_id,
                            session.run_id,
                            str(session.pending_approval.get("tool", "")),
                            str(session.pending_approval.get("risk_level", "high")),
                            redact_secrets(
                                json.dumps(
                                    session.pending_approval.get("arguments", {}),
                                    default=str,
                                ),
                                extra_secrets=combined_secrets,
                            ),
                            session.updated_at,
                        ),
                    )

        import json
        from app.agent.store import log_history_persistence_diagnostics

        log_history_persistence_diagnostics(
            "persist",
            backend="postgres",
            run_id=session.run_id,
            history_items=json.loads(fields["history_json"]),
        )

    def get_session(self, run_id: str) -> AgentSession | None:
        """Load an AgentSession by run_id."""
        from app.agent.store import deserialize_session_row, log_history_persistence_diagnostics

        self._ensure_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = %s",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            session = deserialize_session_row(row)
            log_history_persistence_diagnostics(
                "load",
                backend="postgres",
                run_id=session.run_id,
                history_items=session.history,
            )
            return session

    def get_snapshot(self, run_id: str) -> AgentRunResult | None:
        """Load a read-only AgentRunResult snapshot by run_id."""
        session = self.get_session(run_id)
        return session.to_result() if session is not None else None

    def list_blocking_run_ids(self) -> set[str]:
        """Return run IDs currently in active or awaiting-approval states."""
        from app.agent.store import _BLOCKING_STATE_VALUES

        self._ensure_schema()
        placeholders = ",".join("%s" for _ in _BLOCKING_STATE_VALUES)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT run_id FROM runs WHERE status IN ({placeholders})",
                _BLOCKING_STATE_VALUES,
            ).fetchall()
            return {str(row["run_id"]) for row in rows}

    def list_snapshots(self, *, limit: int = 20) -> list[AgentRunResult]:
        """List persisted runs newest-first."""
        from app.agent.store import deserialize_session_row

        self._ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT %s",
                (limit,),
            ).fetchall()
            return [deserialize_session_row(row).to_result() for row in rows]

    def consume_approval_token(
        self,
        *,
        run_id: str,
        approval_id: str,
        decision: Literal["approve", "reject"],
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Atomically verify and consume a pending approval token in Postgres."""
        import json

        self._ensure_schema()
        now = datetime.now(timezone.utc)
        new_status = "approved" if decision == "approve" else "rejected"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approval_tokens WHERE approval_id = %s",
                (approval_id,),
            ).fetchone()
            if row is None or row["run_id"] != run_id:
                raise DevPilotError(
                    "Approval ID does not match the pending operation.",
                    error_code="APPROVAL_MISMATCH",
                    status_code=409,
                )
            if row["status"] != "pending":
                raise DevPilotError(
                    "Approval token has already been used.",
                    error_code="APPROVAL_ALREADY_USED",
                    status_code=409,
                )
            cursor = conn.execute(
                """
                UPDATE approval_tokens
                SET status = %s, decision_reason = %s, decided_at = %s
                WHERE approval_id = %s AND run_id = %s AND status = 'pending'
                """,
                (new_status, reason, now, approval_id, run_id),
            )
            if cursor.rowcount != 1:
                raise DevPilotError(
                    "Approval token has already been used.",
                    error_code="APPROVAL_ALREADY_USED",
                    status_code=409,
                )
            return {
                "approval_id": row["approval_id"],
                "tool_name": row["tool_name"],
                "arguments": json.loads(row["arguments_json"]),
                "status": new_status,
            }

    def acquire_run_lease(
        self, run_id: str, *, owner: str, lease_seconds: int = 90
    ) -> bool:
        """Atomically claim a lease on an active run so serverless step workers never double-run."""
        from app.agent.orchestrator import AgentState

        self._ensure_schema()
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=lease_seconds)
        claimable = (
            AgentState.PENDING.value,
            AgentState.PLANNING.value,
            AgentState.EXECUTING.value,
        )
        placeholders = ",".join("%s" for _ in claimable)
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE runs
                SET lease_owner = %s, lease_expires_at = %s
                WHERE run_id = %s
                  AND status IN ({placeholders})
                  AND (lease_expires_at IS NULL OR lease_expires_at < %s)
                """,
                (owner, expires_at, run_id, *claimable, now),
            )
            return cursor.rowcount == 1

    def release_run_lease(self, run_id: str, *, owner: str) -> None:
        """Release a run execution lease held by owner."""
        self._ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET lease_owner = NULL, lease_expires_at = NULL
                WHERE run_id = %s AND lease_owner = %s
                """,
                (run_id, owner),
            )

    def clear_run_lease(self, run_id: str) -> None:
        """Clear any active lease on run_id (used on cancellation or terminal override)."""
        self._ensure_schema()
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET lease_owner = NULL, lease_expires_at = NULL WHERE run_id = %s",
                (run_id,),
            )

    def revoke_pending_approvals(self, run_id: str, *, reason: str) -> int:
        """Revoke any pending approval tokens belonging to a cancelled run."""
        self._ensure_schema()
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE approval_tokens
                SET status = 'rejected', decision_reason = %s, decided_at = %s
                WHERE run_id = %s AND status = 'pending'
                """,
                (reason, now, run_id),
            )
            return int(cursor.rowcount)

    def ensure_workspace(self, workspace_id: str) -> str:
        """Ensure a logical workspace entry exists in Postgres and return its workspace_id."""
        self._ensure_schema()
        now = datetime.now(timezone.utc)
        display_path = f"/workspaces/{workspace_id}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workspaces (workspace_id, display_path, created_at)
                VALUES (%s, %s, %s)
                ON CONFLICT (workspace_id) DO NOTHING
                """,
                (workspace_id, display_path, now),
            )
        return workspace_id

    def get_active_workspace_id(self) -> str:
        """Return the persisted active workspace ID in Postgres."""
        self._ensure_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_workspace_id FROM workspace_settings WHERE scope = 'global'"
            ).fetchone()
            if row is None:
                return _DEFAULT_WORKSPACE_ID
            return str(row["active_workspace_id"])

    def set_active_workspace_id(self, workspace_id: str) -> str:
        """Persist active workspace selection cleanly across serverless cold starts."""
        self.ensure_workspace(workspace_id)
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workspace_settings (scope, active_workspace_id, updated_at)
                VALUES ('global', %s, %s)
                ON CONFLICT (scope) DO UPDATE SET
                    active_workspace_id = EXCLUDED.active_workspace_id,
                    updated_at = EXCLUDED.updated_at
                """,
                (workspace_id, now),
            )
        return workspace_id

    def list_workspace_files(self, workspace_id: str) -> list[dict[str, Any]]:
        """List all persisted file metadata rows inside a workspace."""
        self.ensure_workspace(workspace_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT path, size_bytes, sha256, revision, updated_at
                FROM workspace_files
                WHERE workspace_id = %s
                ORDER BY LOWER(path) ASC
                """,
                (workspace_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_workspace_file(self, workspace_id: str, path: str) -> dict[str, Any] | None:
        """Retrieve a workspace file's metadata and content from Postgres."""
        self._ensure_schema()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT path, content, size_bytes, sha256, revision, updated_at
                FROM workspace_files
                WHERE workspace_id = %s AND path = %s
                """,
                (workspace_id, path),
            ).fetchone()
            return dict(row) if row is not None else None

    def upsert_workspace_file(
        self,
        workspace_id: str,
        path: str,
        *,
        content: str,
        size_bytes: int,
        sha256: str,
    ) -> None:
        """Create or update a file row inside a Postgres virtual workspace."""
        self.ensure_workspace(workspace_id)
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workspace_files (
                    workspace_id, path, content, size_bytes, sha256, revision, updated_at
                ) VALUES (%s, %s, %s, %s, %s, 1, %s)
                ON CONFLICT (workspace_id, path) DO UPDATE SET
                    content = EXCLUDED.content,
                    size_bytes = EXCLUDED.size_bytes,
                    sha256 = EXCLUDED.sha256,
                    revision = workspace_files.revision + 1,
                    updated_at = EXCLUDED.updated_at
                """,
                (workspace_id, path, content, size_bytes, sha256, now),
            )

    def delete_workspace_file(self, workspace_id: str, path: str) -> bool:
        """Delete a file row inside a Postgres virtual workspace."""
        self._ensure_schema()
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM workspace_files WHERE workspace_id = %s AND path = %s",
                (workspace_id, path),
            )
            return cursor.rowcount > 0
