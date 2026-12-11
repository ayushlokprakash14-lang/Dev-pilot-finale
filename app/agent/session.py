"""Thread-safe and serverless-capable run session manager backed by SQLite or Postgres."""

from datetime import datetime, timezone
import threading
from typing import Any, Literal
from uuid import uuid4

from app.agent.llm import AgentPlanner
from app.agent.orchestrator import (
    AgentOrchestrator,
    AgentRunResult,
    AgentSession,
    AgentState,
    ExecutionLogEntry,
)
from app.config import Settings
from app.models.errors import ConfigurationError, DevPilotError
from app.security import SecurityPolicy, WorkspaceGuard, redact_secrets
from app.storage.workspace_backend import LocalWorkspaceBackend, WorkspaceBackend
from app.tools import create_default_tool_registry

_BLOCKING_RUN_STATES: frozenset[AgentState] = frozenset(
    {
        AgentState.PENDING,
        AgentState.PLANNING,
        AgentState.EXECUTING,
        AgentState.VERIFYING,
        AgentState.AWAITING_APPROVAL,
    }
)


class RunManager:
    """Manages active, persisted, resumable, and step-driven DevPilot runs."""

    def __init__(
        self,
        run_store: Any | None = None,
        *,
        execution_mode: Literal["local", "serverless"] = "local",
    ) -> None:
        self._lock = threading.Lock()
        self._store = run_store
        self.execution_mode = execution_mode
        self._sessions: dict[str, AgentSession] = {}
        self._snapshots: dict[str, AgentRunResult] = {}
        self._orchestrators: dict[str, AgentOrchestrator] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._resuming: set[str] = set()
        if (
            self._store is not None
            and self.execution_mode == "local"
            and hasattr(self._store, "mark_active_runs_interrupted")
        ):
            self._store.mark_active_runs_interrupted()

    @staticmethod
    def _build_orchestrator(
        settings: Settings,
        *,
        planner_factory: object | None = None,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> AgentOrchestrator:
        if workspace_backend is not None:
            policy = workspace_backend.security_policy
            backend = workspace_backend
        else:
            guard = WorkspaceGuard(settings.workspace_root)
            policy = SecurityPolicy(
                workspace_guard=guard,
                require_approval_for_risky_ops=settings.require_approval_for_risky_ops,
            )
            backend = LocalWorkspaceBackend(policy)

        registry = create_default_tool_registry(policy, workspace_backend=backend)
        planner: AgentPlanner | None = (
            planner_factory(settings) if callable(planner_factory) else None
        )
        if planner is None and not settings.is_gemini_configured:
            raise ConfigurationError(
                "Gemini API key is not configured. Set DEVPILOT_GEMINI_API_KEY in environment variables."
            )
        return AgentOrchestrator(
            settings=settings,
            tool_registry=registry,
            security_policy=policy,
            planner=planner,
            workspace_backend=backend,
        )

    def _persist_session(
        self, session: AgentSession, orchestrator: AgentOrchestrator | None = None
    ) -> None:
        if self._store is not None:
            secrets = orchestrator._secret_tuple if orchestrator is not None else ()
            self._store.save_session(session, extra_secrets=secrets)

    def _store_snapshot(
        self,
        run_id: str,
        snapshot: AgentRunResult,
        session: AgentSession,
        orchestrator: AgentOrchestrator,
    ) -> None:
        self._persist_session(session, orchestrator)
        with self._lock:
            self._snapshots[run_id] = snapshot
            if snapshot.status not in _BLOCKING_RUN_STATES:
                self._resuming.discard(run_id)

    def start_run(
        self,
        objective: str,
        *,
        settings: Settings,
        planner_factory: object | None = None,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> AgentRunResult:
        """Validate configuration, persist initial run session, and start or queue execution."""
        cleaned = objective.strip()
        orchestrator = self._build_orchestrator(
            settings,
            planner_factory=planner_factory,
            workspace_backend=workspace_backend,
        )
        run_id = uuid4().hex
        session = AgentSession(
            run_id=run_id,
            objective=cleaned,
            workspace_root=orchestrator.workspace_backend.workspace_label,
            status=AgentState.PENDING,
            max_steps=orchestrator.max_steps,
            max_retries=orchestrator.max_retries,
            max_consecutive_planning_failures=orchestrator.max_consecutive_planning_failures,
        )
        initial_snapshot = session.to_result()

        with self._lock:
            self._sessions[run_id] = session
            self._snapshots[run_id] = initial_snapshot
            self._orchestrators[run_id] = orchestrator
        self._persist_session(session, orchestrator)

        if self.execution_mode == "serverless":
            # In stateless serverless mode, /api/v1/agent/runs/{run_id}/step advances runs durably.
            return initial_snapshot

        def _worker() -> None:
            try:
                completed_session = orchestrator.run_session(
                    session,
                    on_update=lambda snap: self._store_snapshot(
                        run_id, snap, session, orchestrator
                    ),
                )
                self._persist_session(completed_session, orchestrator)
                final_snap = completed_session.to_result()
                with self._lock:
                    self._sessions[run_id] = completed_session
                    self._snapshots[run_id] = final_snap
            except Exception as exc:  # Defensive boundary so worker never dies silently
                session.status = AgentState.FAILED
                session.error = orchestrator._sanitize_text(str(exc))
                self._persist_session(session, orchestrator)
                fail_snap = session.to_result()
                with self._lock:
                    self._snapshots[run_id] = fail_snap

        thread = threading.Thread(target=_worker, name=f"devpilot-run-{run_id[:8]}", daemon=True)
        with self._lock:
            self._threads[run_id] = thread
        thread.start()
        return initial_snapshot

    def step_run(
        self,
        run_id: str,
        *,
        settings: Settings,
        planner_factory: object | None = None,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> AgentRunResult:
        """Advance a serverless run by one durable checkpointed step under a short lease."""
        if self.execution_mode != "serverless":
            return self.get_run(run_id)

        # Ensure run exists (returns 404 RUN_NOT_FOUND cleanly if missing)
        current_snap = self.get_run(run_id)
        if current_snap.status not in {
            AgentState.PENDING,
            AgentState.PLANNING,
            AgentState.EXECUTING,
        }:
            return current_snap

        orchestrator = self._build_orchestrator(
            settings,
            planner_factory=planner_factory,
            workspace_backend=workspace_backend,
        )

        lease_owner = f"worker-{uuid4().hex}"
        if self._store is not None and hasattr(self._store, "acquire_run_lease"):
            acquired = self._store.acquire_run_lease(
                run_id, owner=lease_owner, lease_seconds=90
            )
            if not acquired:
                return self.get_run(run_id)

        try:
            session = (
                self._store.get_session(run_id)
                if self._store is not None
                else self._sessions.get(run_id)
            )
            if session is None:
                raise DevPilotError(
                    f"Run '{run_id}' was not found.",
                    error_code="RUN_NOT_FOUND",
                    status_code=404,
                )

            try:
                updated = orchestrator.step_session(session)
            except DevPilotError:
                raise
            except Exception as exc:
                session.status = AgentState.FAILED
                session.error = orchestrator._sanitize_text(str(exc))
                session.stop_reason = session.error
                updated = session

            if self._store is not None:
                latest = self._store.get_snapshot(run_id)
                if latest is not None and latest.status == AgentState.INTERRUPTED:
                    return latest

            self._persist_session(updated, orchestrator)
            snap = updated.to_result()
            with self._lock:
                self._sessions[run_id] = updated
                self._snapshots[run_id] = snap
            return snap
        finally:
            if self._store is not None and hasattr(self._store, "release_run_lease"):
                self._store.release_run_lease(run_id, owner=lease_owner)

    def cancel_run(self, run_id: str, *, reason: str | None = None) -> AgentRunResult:
        """Cancel an active or awaiting-approval run safely across local and serverless stores."""
        with self._lock:
            session = None if self.execution_mode == "serverless" else self._sessions.get(run_id)
            if session is None and self._store is not None:
                session = self._store.get_session(run_id)

            if session is None:
                raise DevPilotError(
                    f"Run '{run_id}' was not found.",
                    error_code="RUN_NOT_FOUND",
                    status_code=404,
                )

            if session.status in {
                AgentState.COMPLETED,
                AgentState.FAILED,
                AgentState.INTERRUPTED,
            }:
                return session.to_result()

            cancel_msg = redact_secrets(
                (reason or "").strip() or "Run was cancelled by user."
            )
            now = datetime.now(timezone.utc)
            session.status = AgentState.INTERRUPTED
            session.error = cancel_msg
            session.stop_reason = cancel_msg
            session.pending_approval = None
            session.pending_call = None
            session.pending_remaining_calls = []
            session.pending_observations = []
            session.updated_at = now
            session.execution_log.append(
                ExecutionLogEntry(
                    step=session.steps_executed,
                    state=AgentState.INTERRUPTED,
                    action="cancel_run",
                    status="cancelled",
                    details={"message": cancel_msg},
                    timestamp=now,
                )
            )

            if self._store is not None:
                if hasattr(self._store, "revoke_pending_approvals"):
                    self._store.revoke_pending_approvals(run_id, reason=cancel_msg)
                if hasattr(self._store, "clear_run_lease"):
                    self._store.clear_run_lease(run_id)
                self._store.save_session(session)

            snap = session.to_result()
            self._sessions[run_id] = session
            self._snapshots[run_id] = snap
            self._resuming.discard(run_id)
            return snap

    def get_run(self, run_id: str) -> AgentRunResult:
        """Return the latest snapshot for a run ID (from persistent store or memory)."""
        if self.execution_mode == "serverless" and self._store is not None:
            persisted = self._store.get_snapshot(run_id)
            if persisted is not None:
                return persisted

        with self._lock:
            snapshot = self._snapshots.get(run_id)
            if snapshot is not None:
                return snapshot.model_copy(deep=True)

        if self._store is not None:
            persisted = self._store.get_snapshot(run_id)
            if persisted is not None:
                return persisted

        raise DevPilotError(
            f"Run '{run_id}' was not found.",
            error_code="RUN_NOT_FOUND",
            status_code=404,
        )

    def list_runs(self, *, limit: int = 20) -> list[AgentRunResult]:
        """Return recent runs ordered newest-first, combining persisted and active state."""
        merged: dict[str, AgentRunResult] = {}
        if self._store is not None:
            for item in self._store.list_snapshots(limit=limit):
                if item.run_id:
                    merged[item.run_id] = item

        if self.execution_mode != "serverless" or self._store is None:
            with self._lock:
                for run_id, snap in self._snapshots.items():
                    merged[run_id] = snap.model_copy(deep=True)

        snapshots = list(merged.values())
        snapshots.sort(
            key=lambda s: s.created_at.timestamp() if s.created_at else 0.0,
            reverse=True,
        )
        return snapshots[:limit]

    def active_blocking_runs_count(self) -> int:
        """Count active or awaiting-approval runs across live memory and persistent store."""
        blocking_ids: set[str] = set()
        if self._store is not None:
            blocking_ids.update(self._store.list_blocking_run_ids())
        if self.execution_mode != "serverless":
            with self._lock:
                for run_id, sess in self._sessions.items():
                    snap = self._snapshots.get(run_id)
                    status = snap.status if snap is not None else sess.status
                    if status in _BLOCKING_RUN_STATES or run_id in self._resuming:
                        blocking_ids.add(run_id)
                    else:
                        blocking_ids.discard(run_id)
                for run_id in self._resuming:
                    blocking_ids.add(run_id)
        return len(blocking_ids)

    def submit_approval(
        self,
        run_id: str,
        *,
        approval_id: str,
        decision: Literal["approve", "reject"],
        reason: str | None = None,
        settings: Settings | None = None,
        planner_factory: object | None = None,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> AgentRunResult:
        """Approve or reject a pending high-risk operation and resume safely."""
        with self._lock:
            session = None if self.execution_mode == "serverless" else self._sessions.get(run_id)
            orchestrator = (
                None if self.execution_mode == "serverless" else self._orchestrators.get(run_id)
            )

            if session is None and self._store is not None:
                session = self._store.get_session(run_id)
                if session is not None:
                    self._sessions[run_id] = session

            if session is None:
                raise DevPilotError(
                    f"Run '{run_id}' was not found.",
                    error_code="RUN_NOT_FOUND",
                    status_code=404,
                )

            expected_ws = (
                workspace_backend.workspace_label
                if workspace_backend is not None
                else (str(settings.workspace_root.resolve()) if settings is not None else None)
            )
            if (
                expected_ws is not None
                and session.workspace_root is not None
                and session.workspace_root != expected_ws
            ):
                raise DevPilotError(
                    "Run belongs to a different workspace and cannot operate in the active workspace.",
                    error_code="WORKSPACE_MISMATCH",
                    status_code=409,
                )

            if approval_id in session.consumed_approval_ids:
                raise DevPilotError(
                    "Approval token has already been used.",
                    error_code="APPROVAL_ALREADY_USED",
                    status_code=409,
                )

            if (
                run_id in self._resuming
                or session.status != AgentState.AWAITING_APPROVAL
                or session.pending_approval is None
            ):
                raise DevPilotError(
                    "Run is not currently awaiting approval.",
                    error_code="INVALID_RUN_STATE",
                    status_code=409,
                )

            if session.pending_approval.get("approval_id") != approval_id:
                raise DevPilotError(
                    "Approval ID does not match the pending operation.",
                    error_code="APPROVAL_MISMATCH",
                    status_code=409,
                )

            # Only build the orchestrator (and its Gemini client) after the request is valid,
            # so invalid or stale approvals fail with a 4xx instead of a configuration 500.
            if orchestrator is None:
                if settings is None:
                    raise DevPilotError(
                        "Cannot reconstruct orchestrator without server settings.",
                        error_code="CONFIGURATION_ERROR",
                        status_code=500,
                    )
                orchestrator = self._build_orchestrator(
                    settings,
                    planner_factory=planner_factory,
                    workspace_backend=workspace_backend,
                )
                self._orchestrators[run_id] = orchestrator

            if self._store is not None:
                self._store.consume_approval_token(
                    run_id=run_id,
                    approval_id=approval_id,
                    decision=decision,
                    reason=reason,
                )

            if decision == "reject":
                updated = orchestrator.resume_session(
                    session,
                    approval_id=approval_id,
                    decision="reject",
                    reason=reason,
                )
                self._sessions[run_id] = updated
                snap = updated.to_result()
                self._snapshots[run_id] = snap
                self._persist_session(updated, orchestrator)
                return snap

            if self.execution_mode == "serverless":
                # Execute ONLY the approved call + remaining calls in that turn durably;
                # subsequent turns continue via /api/v1/agent/runs/{run_id}/step.
                try:
                    updated = orchestrator.resume_session(
                        session,
                        approval_id=approval_id,
                        decision="approve",
                        reason=reason,
                        continue_loop=False,
                    )
                except Exception as exc:
                    session.status = AgentState.FAILED
                    session.error = orchestrator._sanitize_text(str(exc))
                    session.stop_reason = session.error
                    self._persist_session(session, orchestrator)
                    raise
                self._sessions[run_id] = updated
                snap = updated.to_result()
                self._snapshots[run_id] = snap
                self._persist_session(updated, orchestrator)
                return snap

            self._resuming.add(run_id)
            immediate_snap = session.to_result()
            immediate_snap.status = AgentState.EXECUTING
            immediate_snap.pending_approval = None
            self._snapshots[run_id] = immediate_snap

        def _resume_worker() -> None:
            try:
                updated = orchestrator.resume_session(
                    session,
                    approval_id=approval_id,
                    decision="approve",
                    reason=reason,
                    on_update=lambda snap: self._store_snapshot(
                        run_id, snap, session, orchestrator
                    ),
                )
                self._persist_session(updated, orchestrator)
                final_snap = updated.to_result()
                with self._lock:
                    self._sessions[run_id] = updated
                    self._snapshots[run_id] = final_snap
                    self._resuming.discard(run_id)
            except Exception as exc:
                session.status = AgentState.FAILED
                session.error = orchestrator._sanitize_text(str(exc))
                self._persist_session(session, orchestrator)
                fail_snap = session.to_result()
                with self._lock:
                    self._snapshots[run_id] = fail_snap
                    self._resuming.discard(run_id)
            finally:
                with self._lock:
                    self._resuming.discard(run_id)

        thread = threading.Thread(
            target=_resume_worker,
            name=f"devpilot-resume-{run_id[:8]}",
            daemon=True,
        )
        with self._lock:
            self._threads[run_id] = thread
        thread.start()
        return immediate_snap
