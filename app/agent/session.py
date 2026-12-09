"""Thread-safe run session manager for live tracking and approval continuation."""

import threading
from typing import Literal
from uuid import uuid4

from app.agent.llm import AgentPlanner
from app.agent.orchestrator import AgentOrchestrator, AgentRunResult, AgentSession, AgentState
from app.config import Settings
from app.models.errors import ConfigurationError, DevPilotError
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import create_default_tool_registry

PlannerFactory = object  # Callable[[Settings], AgentPlanner] | None


class RunManager:
    """Manages active and completed DevPilot runs and approval continuations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, AgentSession] = {}
        self._snapshots: dict[str, AgentRunResult] = {}
        self._orchestrators: dict[str, AgentOrchestrator] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._resuming: set[str] = set()

    @staticmethod
    def _build_orchestrator(
        settings: Settings,
        *,
        planner_factory: object | None = None,
    ) -> AgentOrchestrator:
        guard = WorkspaceGuard(settings.workspace_root)
        policy = SecurityPolicy(
            workspace_guard=guard,
            require_approval_for_risky_ops=settings.require_approval_for_risky_ops,
        )
        registry = create_default_tool_registry(policy)
        planner: AgentPlanner | None = (
            planner_factory(settings) if callable(planner_factory) else None
        )
        if planner is None and not settings.is_gemini_configured:
            raise ConfigurationError(
                "Gemini API key is not configured. Set DEVPILOT_GEMINI_API_KEY in .env."
            )
        return AgentOrchestrator(
            settings=settings,
            tool_registry=registry,
            security_policy=policy,
            planner=planner,
        )

    def _store_snapshot(self, run_id: str, snapshot: AgentRunResult) -> None:
        with self._lock:
            self._snapshots[run_id] = snapshot

    def start_run(
        self,
        objective: str,
        *,
        settings: Settings,
        planner_factory: object | None = None,
    ) -> AgentRunResult:
        """Validate configuration, create a run session, and execute asynchronously."""
        cleaned = objective.strip()
        orchestrator = self._build_orchestrator(settings, planner_factory=planner_factory)
        run_id = uuid4().hex
        session = AgentSession(
            run_id=run_id,
            objective=cleaned,
            status=AgentState.PENDING,
        )
        initial_snapshot = session.to_result()

        with self._lock:
            self._sessions[run_id] = session
            self._snapshots[run_id] = initial_snapshot
            self._orchestrators[run_id] = orchestrator

        def _worker() -> None:
            try:
                completed_session = orchestrator.run_session(
                    session,
                    on_update=lambda snap: self._store_snapshot(run_id, snap),
                )
                with self._lock:
                    self._sessions[run_id] = completed_session
                    self._snapshots[run_id] = completed_session.to_result()
            except Exception as exc:  # Defensive boundary so worker never dies silently
                with self._lock:
                    session.status = AgentState.FAILED
                    session.error = orchestrator._sanitize_text(str(exc))
                    self._snapshots[run_id] = session.to_result()

        thread = threading.Thread(target=_worker, name=f"devpilot-run-{run_id[:8]}", daemon=True)
        with self._lock:
            self._threads[run_id] = thread
        thread.start()
        return initial_snapshot

    def get_run(self, run_id: str) -> AgentRunResult:
        """Return the latest snapshot for a run ID."""
        with self._lock:
            snapshot = self._snapshots.get(run_id)
            if snapshot is None:
                raise DevPilotError(
                    f"Run '{run_id}' was not found.",
                    error_code="RUN_NOT_FOUND",
                    status_code=404,
                )
            return snapshot.model_copy(deep=True)

    def list_runs(self, *, limit: int = 20) -> list[AgentRunResult]:
        """Return recent runs ordered newest-first."""
        with self._lock:
            snapshots = [s.model_copy(deep=True) for s in self._snapshots.values()]
        snapshots.sort(
            key=lambda s: s.created_at.timestamp() if s.created_at else 0.0,
            reverse=True,
        )
        return snapshots[:limit]

    def submit_approval(
        self,
        run_id: str,
        *,
        approval_id: str,
        decision: Literal["approve", "reject"],
        reason: str | None = None,
    ) -> AgentRunResult:
        """Approve or reject a pending high-risk operation and resume safely."""
        with self._lock:
            session = self._sessions.get(run_id)
            orchestrator = self._orchestrators.get(run_id)
            if session is None or orchestrator is None:
                raise DevPilotError(
                    f"Run '{run_id}' was not found.",
                    error_code="RUN_NOT_FOUND",
                    status_code=404,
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
                return snap

            self._resuming.add(run_id)
            immediate_snap = session.to_result()
            immediate_snap.status = AgentState.EXECUTING
            self._snapshots[run_id] = immediate_snap

        def _resume_worker() -> None:
            try:
                updated = orchestrator.resume_session(
                    session,
                    approval_id=approval_id,
                    decision="approve",
                    reason=reason,
                    on_update=lambda snap: self._store_snapshot(run_id, snap),
                )
                with self._lock:
                    self._sessions[run_id] = updated
                    self._snapshots[run_id] = updated.to_result()
            except Exception as exc:
                with self._lock:
                    session.status = AgentState.FAILED
                    session.error = orchestrator._sanitize_text(str(exc))
                    self._snapshots[run_id] = session.to_result()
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
