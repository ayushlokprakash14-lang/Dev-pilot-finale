"""SQLite-backed persistent run and approval storage for DevPilot."""

from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Literal, Mapping, Sequence

from app.agent.context import ContextManager
from app.agent.llm import (
    ConversationMessage,
    ExecutionPlan,
    PlannedToolCall,
    ToolObservation,
    count_content_parts,
    summarize_content_signatures,
)
from app.agent.orchestrator import AgentRunResult, AgentSession, AgentState, ExecutionLogEntry
from app.models.errors import DevPilotError
from app.security.policy import redact_secrets
from app.verification import FileExpectation, VerificationResult

logger = logging.getLogger("devpilot.store")


def log_history_persistence_diagnostics(
    stage: Literal["persist", "load"],
    *,
    backend: str,
    run_id: str,
    history_items: Sequence[Any],
) -> None:
    """Emit non-sensitive Stage C (persist) and Stage D (load) conversation signature diagnostics."""
    contents = len(history_items)
    total_parts = 0
    total_fc = 0
    signed_fc = 0
    payload_turns = 0
    fallback_turns = 0
    paired_fr_turns = 0
    last_had_fc = False

    for item in history_items:
        if isinstance(item, Mapping):
            role = item.get("role")
            payload = item.get("raw_model_content_payload")
            tool_calls = item.get("tool_calls") or []
            tool_results = item.get("tool_results") or []
            text = item.get("text")
        else:
            role = getattr(item, "role", None)
            payload = getattr(item, "raw_model_content_payload", None)
            tool_calls = getattr(item, "tool_calls", None) or []
            tool_results = getattr(item, "tool_results", None) or []
            text = getattr(item, "text", None)

        if role == "model":
            if payload is not None:
                payload_turns += 1
                total_parts += count_content_parts(payload)
                fc_count, signed_count = summarize_content_signatures(payload)
                total_fc += fc_count
                signed_fc += signed_count
                last_had_fc = fc_count > 0 or bool(tool_calls)
            else:
                total_parts += (1 if text else 0) + len(tool_calls)
                total_fc += len(tool_calls)
                if tool_calls:
                    fallback_turns += 1
                last_had_fc = bool(tool_calls)
        elif role == "tool":
            total_parts += len(tool_results)
            if last_had_fc and tool_results:
                paired_fr_turns += 1
            last_had_fc = False
        else:
            total_parts += 1
            last_had_fc = False

    stage_label = "Stage C persisted" if stage == "persist" else "Stage D loaded"
    logger.info(
        "%s conversation history (%s): run_id=%s contents=%d parts=%d function_call_parts=%d "
        "signed_fc_parts=%d payload_turns=%d fallback_turns=%d paired_fr_turns=%d",
        stage_label,
        backend,
        run_id,
        contents,
        total_parts,
        total_fc,
        signed_fc,
        payload_turns,
        fallback_turns,
        paired_fr_turns,
    )

_ACTIVE_STATE_VALUES: tuple[str, ...] = (
    AgentState.PENDING.value,
    AgentState.PLANNING.value,
    AgentState.EXECUTING.value,
    AgentState.VERIFYING.value,
)
_BLOCKING_STATE_VALUES: tuple[str, ...] = (
    *_ACTIVE_STATE_VALUES,
    AgentState.AWAITING_APPROVAL.value,
)


class SQLiteRunStore:
    """Thread-safe SQLite store for persisting runs, budgets, logs, and approval tokens."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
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
                        verified INTEGER NOT NULL DEFAULT 0,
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
                        lease_expires_at TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                # Safe additive schema migration for pre-Phase-6/7 DBs
                existing_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(runs);").fetchall()
                }
                if "context_json" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE runs ADD COLUMN context_json TEXT NOT NULL DEFAULT '{}';"
                    )
                if "stop_reason" not in existing_cols:
                    conn.execute("ALTER TABLE runs ADD COLUMN stop_reason TEXT;")
                if "workspace_root" not in existing_cols:
                    conn.execute("ALTER TABLE runs ADD COLUMN workspace_root TEXT;")
                if "lease_owner" not in existing_cols:
                    conn.execute("ALTER TABLE runs ADD COLUMN lease_owner TEXT;")
                if "lease_expires_at" not in existing_cols:
                    conn.execute("ALTER TABLE runs ADD COLUMN lease_expires_at TEXT;")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs (created_at DESC);"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS approval_tokens (
                        approval_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL,
                        tool_name TEXT NOT NULL,
                        risk_level TEXT NOT NULL,
                        arguments_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        decision_reason TEXT,
                        created_at TEXT NOT NULL,
                        decided_at TEXT,
                        FOREIGN KEY (run_id) REFERENCES runs (run_id) ON DELETE CASCADE
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_approvals_run_id ON approval_tokens (run_id);"
                )

    @staticmethod
    def _scrub_json(value: Any, extra_secrets: tuple[str, ...]) -> str:
        return _scrub_json_payload(value, extra_secrets)

    @staticmethod
    def _scrub_text(value: str | None, extra_secrets: tuple[str, ...]) -> str | None:
        if value is None:
            return None
        return redact_secrets(value, extra_secrets=extra_secrets)

    @staticmethod
    def _row_to_session(row: sqlite3.Row | Mapping[str, Any]) -> AgentSession:
        return deserialize_session_row(row)

    def save_session(
        self, session: AgentSession, *, extra_secrets: tuple[str, ...] = ()
    ) -> None:
        """Persist or update an AgentSession and any pending approval token."""
        plan_json = (
            self._scrub_json(session.plan.model_dump(mode="json"), extra_secrets)
            if session.plan
            else None
        )
        pending_approval_json = (
            self._scrub_json(session.pending_approval, extra_secrets)
            if session.pending_approval is not None
            else None
        )
        pending_call_json = (
            self._scrub_json(session.pending_call.model_dump(mode="json"), extra_secrets)
            if session.pending_call is not None
            else None
        )
        execution_log_json = self._scrub_json(
            [e.model_dump(mode="json") for e in session.execution_log], extra_secrets
        )
        verification_json = self._scrub_json(
            [v.model_dump(mode="json") for v in session.verification_results], extra_secrets
        )
        history_json = self._scrub_json(
            [m.model_dump(mode="json") for m in session.history], extra_secrets
        )
        remaining_json = self._scrub_json(
            [c.model_dump(mode="json") for c in session.pending_remaining_calls], extra_secrets
        )
        obs_json = self._scrub_json(
            [o.model_dump(mode="json") for o in session.pending_observations], extra_secrets
        )
        expectations_json = self._scrub_json(
            [f.model_dump(mode="json") for f in session.file_expectations], extra_secrets
        )

        with self._lock:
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
                        context_json, stop_reason,
                        error, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        status = excluded.status,
                        plan_json = excluded.plan_json,
                        final_summary = excluded.final_summary,
                        steps_executed = excluded.steps_executed,
                        retries_used = excluded.retries_used,
                        planning_failures = excluded.planning_failures,
                        max_steps = excluded.max_steps,
                        max_retries = excluded.max_retries,
                        max_consecutive_planning_failures = excluded.max_consecutive_planning_failures,
                        execution_log_json = excluded.execution_log_json,
                        modified_files_json = excluded.modified_files_json,
                        verification_results_json = excluded.verification_results_json,
                        verified = excluded.verified,
                        pending_approval_json = excluded.pending_approval_json,
                        pending_call_json = excluded.pending_call_json,
                        pending_remaining_calls_json = excluded.pending_remaining_calls_json,
                        pending_observations_json = excluded.pending_observations_json,
                        history_json = excluded.history_json,
                        file_expectations_json = excluded.file_expectations_json,
                        consumed_approval_ids_json = excluded.consumed_approval_ids_json,
                        completed_mutations_json = excluded.completed_mutations_json,
                        context_json = excluded.context_json,
                        stop_reason = excluded.stop_reason,
                        error = excluded.error,
                        updated_at = excluded.updated_at
                    """,
                    (
                        session.run_id,
                        self._scrub_text(session.objective, extra_secrets),
                        session.workspace_root,
                        session.status.value,
                        plan_json,
                        self._scrub_text(session.final_summary, extra_secrets),
                        session.steps_executed,
                        session.retries_used,
                        session.planning_failures,
                        session.max_steps,
                        session.max_retries,
                        session.max_consecutive_planning_failures,
                        execution_log_json,
                        self._scrub_json(session.modified_files, extra_secrets),
                        verification_json,
                        1 if session.verified else 0,
                        pending_approval_json,
                        pending_call_json,
                        remaining_json,
                        obs_json,
                        history_json,
                        expectations_json,
                        json.dumps(sorted(session.consumed_approval_ids)),
                        json.dumps(sorted(session.completed_mutations)),
                        self._scrub_json(
                            session.context_manager.model_dump(mode="json"), extra_secrets
                        ),
                        self._scrub_text(session.stop_reason, extra_secrets),
                        self._scrub_text(session.error, extra_secrets),
                        session.created_at.isoformat(),
                        session.updated_at.isoformat(),
                    ),
                )

                if session.status == AgentState.AWAITING_APPROVAL and session.pending_approval:
                    approval_id = session.pending_approval.get("approval_id")
                    if isinstance(approval_id, str) and approval_id:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO approval_tokens (
                                approval_id, run_id, tool_name, risk_level,
                                arguments_json, status, created_at
                            ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
                            """,
                            (
                                approval_id,
                                session.run_id,
                                str(session.pending_approval.get("tool", "")),
                                str(session.pending_approval.get("risk_level", "high")),
                                self._scrub_json(
                                    session.pending_approval.get("arguments", {}),
                                    extra_secrets,
                                ),
                                session.updated_at.isoformat(),
                            ),
                        )

        log_history_persistence_diagnostics(
            "persist",
            backend="sqlite",
            run_id=session.run_id,
            history_items=json.loads(history_json),
        )

    def get_session(self, run_id: str) -> AgentSession | None:
        """Load a persisted AgentSession by run_id."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    return None
                session = self._row_to_session(row)
                log_history_persistence_diagnostics(
                    "load",
                    backend="sqlite",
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
        placeholders = ",".join("?" for _ in _BLOCKING_STATE_VALUES)
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT run_id FROM runs WHERE status IN ({placeholders})",
                    _BLOCKING_STATE_VALUES,
                ).fetchall()
                return {str(row["run_id"]) for row in rows}

    def list_snapshots(self, *, limit: int = 20) -> list[AgentRunResult]:
        """List persisted runs newest-first."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [self._row_to_session(row).to_result() for row in rows]

    def mark_active_runs_interrupted(self) -> int:
        """Transition any runs left active from a prior backend process to INTERRUPTED."""
        now = datetime.now(timezone.utc)
        reason = "Run was interrupted because the backend process restarted before completion."
        placeholders = ",".join("?" for _ in _ACTIVE_STATE_VALUES)
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM runs WHERE status IN ({placeholders})",
                    _ACTIVE_STATE_VALUES,
                ).fetchall()
                for row in rows:
                    session = self._row_to_session(row)
                    session.status = AgentState.INTERRUPTED
                    session.error = reason
                    session.updated_at = now
                    session.execution_log.append(
                        ExecutionLogEntry(
                            step=session.steps_executed,
                            state=AgentState.INTERRUPTED,
                            action="process_restart",
                            status="interrupted",
                            details={"message": reason},
                            timestamp=now,
                        )
                    )
                    conn.execute(
                        """
                        UPDATE runs
                        SET status = ?, error = ?, execution_log_json = ?, updated_at = ?
                        WHERE run_id = ?
                        """,
                        (
                            session.status.value,
                            session.error,
                            json.dumps([e.model_dump(mode="json") for e in session.execution_log]),
                            now.isoformat(),
                            session.run_id,
                        ),
                    )
                return len(rows)

    def consume_approval_token(
        self,
        *,
        run_id: str,
        approval_id: str,
        decision: Literal["approve", "reject"],
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Atomically verify and consume a pending approval token in SQLite."""
        now_iso = datetime.now(timezone.utc).isoformat()
        new_status = "approved" if decision == "approve" else "rejected"

        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM approval_tokens WHERE approval_id = ?",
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
                    SET status = ?, decision_reason = ?, decided_at = ?
                    WHERE approval_id = ? AND run_id = ? AND status = 'pending'
                    """,
                    (new_status, reason, now_iso, approval_id, run_id),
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
        """Atomically claim a short execution lease on an active run row."""
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(seconds=lease_seconds)).isoformat()
        now_iso = now.isoformat()
        claimable = (
            AgentState.PENDING.value,
            AgentState.PLANNING.value,
            AgentState.EXECUTING.value,
        )
        placeholders = ",".join("?" for _ in claimable)
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    f"""
                    UPDATE runs
                    SET lease_owner = ?, lease_expires_at = ?
                    WHERE run_id = ?
                      AND status IN ({placeholders})
                      AND (lease_expires_at IS NULL OR lease_expires_at < ?)
                    """,
                    (owner, expires_at, run_id, *claimable, now_iso),
                )
                return cursor.rowcount == 1

    def release_run_lease(self, run_id: str, *, owner: str) -> None:
        """Release an active run lease held by owner."""
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE runs
                    SET lease_owner = NULL, lease_expires_at = NULL
                    WHERE run_id = ? AND lease_owner = ?
                    """,
                    (run_id, owner),
                )

    def clear_run_lease(self, run_id: str) -> None:
        """Clear any lease on run_id (used on cancellation or terminal override)."""
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE runs SET lease_owner = NULL, lease_expires_at = NULL WHERE run_id = ?",
                    (run_id,),
                )

    def revoke_pending_approvals(self, run_id: str, *, reason: str) -> int:
        """Revoke any pending approval tokens belonging to a cancelled run."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    UPDATE approval_tokens
                    SET status = 'rejected', decision_reason = ?, decided_at = ?
                    WHERE run_id = ? AND status = 'pending'
                    """,
                    (reason, now_iso, run_id),
                )
                return cursor.rowcount


_OPAQUE_GEMINI_FIELDS: frozenset[str] = frozenset(
    {"thought_signature", "thoughtSignature"}
)


def _scrub_structure(value: Any, extra_secrets: tuple[str, ...]) -> Any:
    """Recursively redact secrets in text fields while preserving opaque thought signatures verbatim."""
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets=extra_secrets)
    if isinstance(value, list):
        return [_scrub_structure(item, extra_secrets) for item in value]
    if isinstance(value, dict):
        scrubbed: dict[Any, Any] = {}
        for key, item in value.items():
            if key in _OPAQUE_GEMINI_FIELDS:
                scrubbed[key] = item
            else:
                scrubbed[key] = _scrub_structure(item, extra_secrets)
        return scrubbed
    return value


def _scrub_json_payload(value: Any, extra_secrets: tuple[str, ...]) -> str:
    sanitized = _scrub_structure(value, extra_secrets)
    return json.dumps(sanitized, default=str)


def _scrub_optional_text(value: str | None, extra_secrets: tuple[str, ...]) -> str | None:
    return None if value is None else redact_secrets(value, extra_secrets=extra_secrets)


def serialize_session_fields(
    session: AgentSession, *, extra_secrets: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Serialize an AgentSession into redacted, DB-ready primitive columns."""
    return {
        "run_id": session.run_id,
        "objective": _scrub_optional_text(session.objective, extra_secrets),
        "workspace_root": session.workspace_root,
        "status": session.status.value,
        "plan_json": (
            _scrub_json_payload(session.plan.model_dump(mode="json"), extra_secrets)
            if session.plan
            else None
        ),
        "final_summary": _scrub_optional_text(session.final_summary, extra_secrets),
        "steps_executed": session.steps_executed,
        "retries_used": session.retries_used,
        "planning_failures": session.planning_failures,
        "max_steps": session.max_steps,
        "max_retries": session.max_retries,
        "max_consecutive_planning_failures": session.max_consecutive_planning_failures,
        "execution_log_json": _scrub_json_payload(
            [e.model_dump(mode="json") for e in session.execution_log], extra_secrets
        ),
        "modified_files_json": _scrub_json_payload(session.modified_files, extra_secrets),
        "verification_results_json": _scrub_json_payload(
            [v.model_dump(mode="json") for v in session.verification_results], extra_secrets
        ),
        "verified": bool(session.verified),
        "pending_approval_json": (
            _scrub_json_payload(session.pending_approval, extra_secrets)
            if session.pending_approval is not None
            else None
        ),
        "pending_call_json": (
            _scrub_json_payload(session.pending_call.model_dump(mode="json"), extra_secrets)
            if session.pending_call is not None
            else None
        ),
        "pending_remaining_calls_json": _scrub_json_payload(
            [c.model_dump(mode="json") for c in session.pending_remaining_calls], extra_secrets
        ),
        "pending_observations_json": _scrub_json_payload(
            [o.model_dump(mode="json") for o in session.pending_observations], extra_secrets
        ),
        "history_json": _scrub_json_payload(
            [m.model_dump(mode="json") for m in session.history], extra_secrets
        ),
        "file_expectations_json": _scrub_json_payload(
            [f.model_dump(mode="json") for f in session.file_expectations], extra_secrets
        ),
        "consumed_approval_ids_json": json.dumps(sorted(session.consumed_approval_ids)),
        "completed_mutations_json": json.dumps(sorted(session.completed_mutations)),
        "context_json": _scrub_json_payload(
            session.context_manager.model_dump(mode="json"), extra_secrets
        ),
        "stop_reason": _scrub_optional_text(session.stop_reason, extra_secrets),
        "error": _scrub_optional_text(session.error, extra_secrets),
        "created_at": session.created_at,
        "updated_at": session.updated_at,
    }


def deserialize_session_row(row: sqlite3.Row | Mapping[str, Any]) -> AgentSession:
    """Reconstruct an AgentSession from a SQLite or PostgreSQL row."""
    plan_raw = json.loads(row["plan_json"]) if row["plan_json"] else None
    pending_approval = (
        json.loads(row["pending_approval_json"]) if row["pending_approval_json"] else None
    )
    pending_call_raw = (
        json.loads(row["pending_call_json"]) if row["pending_call_json"] else None
    )
    created_raw = row["created_at"]
    updated_raw = row["updated_at"]
    created_at = (
        created_raw
        if isinstance(created_raw, datetime)
        else datetime.fromisoformat(str(created_raw))
    )
    updated_at = (
        updated_raw
        if isinstance(updated_raw, datetime)
        else datetime.fromisoformat(str(updated_raw))
    )
    return AgentSession(
        run_id=row["run_id"],
        objective=row["objective"],
        workspace_root=row["workspace_root"],
        status=AgentState(row["status"]),
        plan=ExecutionPlan.model_validate(plan_raw) if plan_raw else None,
        final_summary=row["final_summary"],
        steps_executed=row["steps_executed"],
        retries_used=row["retries_used"],
        planning_failures=row["planning_failures"],
        max_steps=row["max_steps"],
        max_retries=row["max_retries"],
        max_consecutive_planning_failures=row["max_consecutive_planning_failures"],
        execution_log=[
            ExecutionLogEntry.model_validate(item)
            for item in json.loads(row["execution_log_json"])
        ],
        modified_files=json.loads(row["modified_files_json"]),
        verification_results=[
            VerificationResult.model_validate(item)
            for item in json.loads(row["verification_results_json"])
        ],
        verified=bool(row["verified"]),
        pending_approval=pending_approval,
        pending_call=(
            PlannedToolCall.model_validate(pending_call_raw) if pending_call_raw else None
        ),
        pending_remaining_calls=[
            PlannedToolCall.model_validate(item)
            for item in json.loads(row["pending_remaining_calls_json"])
        ],
        pending_observations=[
            ToolObservation.model_validate(item)
            for item in json.loads(row["pending_observations_json"])
        ],
        history=[
            ConversationMessage.model_validate(item)
            for item in json.loads(row["history_json"])
        ],
        file_expectations=[
            FileExpectation.model_validate(item)
            for item in json.loads(row["file_expectations_json"])
        ],
        consumed_approval_ids=set(json.loads(row["consumed_approval_ids_json"])),
        completed_mutations=set(json.loads(row["completed_mutations_json"])),
        context_manager=ContextManager.model_validate(
            json.loads(row["context_json"]) if row["context_json"] else {}
        ),
        stop_reason=row["stop_reason"],
        error=row["error"],
        created_at=created_at,
        updated_at=updated_at,
    )
