"""Central DevPilot agent orchestrator implementing a bounded, verifiable loop."""

from collections.abc import Callable
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import inspect
import json
import logging
import time
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.agent.context import ContextManager
from app.agent.llm import (
    AgentPlanner,
    ConversationMessage,
    ExecutionPlan,
    GeminiPlanner,
    PlannedToolCall,
    PlannerTurn,
    ToolObservation,
    count_content_parts,
    summarize_content_signatures,
)
from app.config import Settings
from app.models.errors import (
    ApprovalRequiredError,
    ConfigurationError,
    DevPilotError,
    PlannerError,
    ToolValidationError,
)
from app.security.policy import RiskLevel, SecurityPolicy, redact_secrets
from app.storage.workspace_backend import LocalWorkspaceBackend, WorkspaceBackend
from app.tools.registry import ToolMetadata, ToolRegistry
from app.verification import (
    FileExpectation,
    ObjectiveVerifier,
    VerificationResult,
    VerificationStatus,
)

logger = logging.getLogger("devpilot.agent")

ApprovalHandler = Callable[[str, dict[str, Any]], bool]
_MUTATING_TOOL_NAMES: frozenset[str] = frozenset({"create_file", "edit_file", "delete_file"})
_REPLAN_ERROR_CODES: frozenset[str] = frozenset(
    {"TOOL_EXECUTION_ERROR", "WORKSPACE_BOUNDARY_VIOLATION", "SECURITY_VIOLATION"}
)
_DEFAULT_TOOL_RATIONALES: dict[str, str] = {
    "list_files": "Inspect workspace files and directory layout.",
    "read_file": "Read workspace file contents to gather context.",
    "create_file": "Create a workspace file required by the objective.",
    "edit_file": "Apply targeted edits to an existing workspace file.",
    "delete_file": "Remove an obsolete workspace file (requires approval).",
}


class AgentState(StrEnum):
    """Lifecycle states of an autonomous engineering run."""

    PENDING = "pending"
    PLANNING = "planning"
    EXECUTING = "executing"
    AWAITING_APPROVAL = "awaiting_approval"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class ExecutionLogEntry(BaseModel):
    """Structured audit record for a single orchestrator step."""

    step: int = Field(ge=0)
    state: AgentState
    action: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AgentRunResult(BaseModel):
    """Outcome and audit trail of a running, paused, or completed agent run."""

    run_id: str | None = None
    objective: str
    workspace_root: str | None = None
    status: AgentState
    plan: ExecutionPlan | None = None
    final_summary: str | None = None
    stop_reason: str | None = None
    steps_executed: int = Field(default=0, ge=0)
    retries_used: int = Field(default=0, ge=0)
    planning_failures: int = Field(default=0, ge=0)
    max_steps: int = Field(default=30, ge=1)
    max_retries: int = Field(default=3, ge=0)
    max_consecutive_planning_failures: int = Field(default=2, ge=1)
    remaining_steps: int = Field(default=30, ge=0)
    execution_log: list[ExecutionLogEntry] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    verification_results: list[VerificationResult] = Field(default_factory=list)
    verified: bool = False
    pending_approval: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class AgentSession(BaseModel):
    """Mutable checkpoint capturing state for live tracking, persistence, and resume."""

    run_id: str = Field(default_factory=lambda: uuid4().hex)
    objective: str
    workspace_root: str | None = None
    status: AgentState = AgentState.PENDING
    plan: ExecutionPlan | None = None
    history: list[ConversationMessage] = Field(default_factory=list)
    context_manager: ContextManager = Field(default_factory=ContextManager)
    steps_executed: int = Field(default=0, ge=0)
    retries_used: int = Field(default=0, ge=0)
    planning_failures: int = Field(default=0, ge=0)
    max_steps: int = Field(default=30, ge=1)
    max_retries: int = Field(default=3, ge=0)
    max_consecutive_planning_failures: int = Field(default=2, ge=1)
    execution_log: list[ExecutionLogEntry] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    file_expectations: list[FileExpectation] = Field(default_factory=list)
    verification_results: list[VerificationResult] = Field(default_factory=list)
    verified: bool = False
    pending_approval: dict[str, Any] | None = None
    pending_call: PlannedToolCall | None = None
    pending_remaining_calls: list[PlannedToolCall] = Field(default_factory=list)
    pending_observations: list[ToolObservation] = Field(default_factory=list)
    consumed_approval_ids: set[str] = Field(default_factory=set)
    completed_mutations: set[str] = Field(default_factory=set)
    final_summary: str | None = None
    stop_reason: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_result(self) -> AgentRunResult:
        """Build an immutable external snapshot from the session state."""
        return AgentRunResult(
            run_id=self.run_id,
            objective=self.objective,
            workspace_root=self.workspace_root,
            status=self.status,
            plan=self.plan.model_copy(deep=True) if self.plan else None,
            final_summary=self.final_summary,
            stop_reason=self.stop_reason,
            steps_executed=self.steps_executed,
            retries_used=self.retries_used,
            planning_failures=self.planning_failures,
            max_steps=self.max_steps,
            max_retries=self.max_retries,
            max_consecutive_planning_failures=self.max_consecutive_planning_failures,
            remaining_steps=max(0, self.max_steps - self.steps_executed),
            execution_log=[entry.model_copy(deep=True) for entry in self.execution_log],
            modified_files=list(self.modified_files),
            verification_results=[
                item.model_copy(deep=True) for item in self.verification_results
            ],
            verified=self.verified,
            pending_approval=(
                dict(self.pending_approval) if self.pending_approval is not None else None
            ),
            error=self.error,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


SessionUpdateCallback = Callable[[AgentRunResult], None]


class AgentOrchestrator:
    """Central coordinator wiring configuration, planner, security policy, and tools."""

    def __init__(
        self,
        *,
        settings: Settings,
        tool_registry: ToolRegistry,
        security_policy: SecurityPolicy,
        planner: AgentPlanner | None = None,
        approval_handler: ApprovalHandler | None = None,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> None:
        self.settings = settings
        self.tool_registry = tool_registry
        self.security_policy = security_policy
        self.planner = planner
        self.approval_handler = approval_handler
        self.workspace_backend = workspace_backend or LocalWorkspaceBackend(security_policy)
        self.max_steps = settings.max_agent_steps
        self.max_retries = settings.max_retries
        self.max_consecutive_planning_failures = settings.max_consecutive_planning_failures
        self._secret_tuple: tuple[str, ...] = settings.secret_values

    def _sanitize_text(self, value: str) -> str:
        return redact_secrets(value, extra_secrets=self._secret_tuple)

    def _sanitize_value(self, value: Any) -> Any:
        if isinstance(value, str):
            sanitized = self._sanitize_text(value)
            if len(sanitized) > 800:
                return f"{sanitized[:800]}... [truncated]"
            return sanitized
        if isinstance(value, dict):
            return {k: self._sanitize_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._sanitize_value(item) for item in value[:50]]
        return value

    def _resolve_planner(self) -> AgentPlanner:
        if self.planner is not None:
            return self.planner
        if not self.settings.is_gemini_configured:
            raise ConfigurationError(
                "Gemini API key is not configured and no custom planner was provided."
            )
        self.planner = GeminiPlanner(settings=self.settings)
        return self.planner

    @staticmethod
    def _emit_update(
        session: AgentSession, on_update: SessionUpdateCallback | None
    ) -> None:
        session.updated_at = datetime.now(timezone.utc)
        if on_update is not None:
            on_update(session.to_result())

    def _record_log(
        self,
        session: AgentSession,
        *,
        step: int,
        state: AgentState,
        action: str,
        status: str,
        details: dict[str, Any] | None = None,
        on_update: SessionUpdateCallback | None = None,
    ) -> None:
        entry = ExecutionLogEntry(
            step=step,
            state=state,
            action=action,
            status=status,
            details=self._sanitize_value(details or {}),
        )
        session.execution_log.append(entry)
        logger.info(
            "Agent run_id=%s step=%d state=%s action=%s status=%s",
            session.run_id,
            step,
            state.value,
            action,
            status,
        )
        self._emit_update(session, on_update)

    def _gather_initial_workspace_context(self, session: AgentSession) -> str | None:
        """Inspect workspace structure prior to planning if list_files is available."""
        try:
            self.tool_registry.get("list_files")
        except KeyError:
            return None

        try:
            listing = self.tool_registry.execute(
                "list_files",
                {"directory": ".", "recursive": True, "max_entries": 50},
                security_policy=self.security_policy,
            )
        except DevPilotError:
            return None

        session.context_manager.record_listing(listing)
        entries = listing.get("entries") or []
        if not entries:
            return "Workspace is currently empty."
        lines = [
            f"- {entry.get('path')} ({entry.get('type')})"
            for entry in entries[:40]
            if isinstance(entry, dict)
        ]
        return "\n".join(lines)

    @staticmethod
    def _invoke_create_plan(
        planner: AgentPlanner,
        *,
        objective: str,
        tools: list[ToolMetadata],
        workspace_context: str | None,
    ) -> ExecutionPlan:
        sig = inspect.signature(planner.create_plan)
        if "workspace_context" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return planner.create_plan(
                objective=objective,
                tools=tools,
                workspace_context=workspace_context,
            )
        return planner.create_plan(objective=objective, tools=tools)

    def _call_with_retry(
        self,
        session: AgentSession,
        operation: Callable[[], Any],
        *,
        action_name: str,
        step: int,
        state: AgentState,
        on_update: SessionUpdateCallback | None = None,
    ) -> Any:
        """Run a planner call with transient/permanent classification and bounded retries."""
        while True:
            try:
                result = operation()
                session.planning_failures = 0
                return result
            except PlannerError as exc:
                if not exc.retryable or session.retries_used >= session.max_retries:
                    self._record_log(
                        session,
                        step=step,
                        state=AgentState.FAILED,
                        action=action_name,
                        status="failed",
                        details={
                            "error_code": exc.error_code,
                            "error": exc.message,
                            "retryable": exc.retryable,
                            "retries_used": session.retries_used,
                            "planning_failures": session.planning_failures,
                        },
                        on_update=on_update,
                    )
                    raise

                session.planning_failures += 1
                if session.planning_failures >= session.max_consecutive_planning_failures:
                    limit_msg = (
                        "Exceeded maximum consecutive planning failures "
                        f"({session.max_consecutive_planning_failures}). Last error: {exc.message}"
                    )
                    self._record_log(
                        session,
                        step=step,
                        state=AgentState.FAILED,
                        action=action_name,
                        status="failed",
                        details={
                            "error_code": "PLANNING_FAILURE_LIMIT",
                            "error": limit_msg,
                            "retries_used": session.retries_used,
                            "planning_failures": session.planning_failures,
                        },
                        on_update=on_update,
                    )
                    raise PlannerError(
                        limit_msg,
                        retryable=False,
                        error_code="PLANNING_FAILURE_LIMIT",
                    ) from exc

                session.retries_used += 1
                backoff_seconds = 0.0
                base_backoff = getattr(self.settings, "gemini_retry_backoff_seconds", 0.0)
                if base_backoff > 0.0:
                    multiplier = 2.0 if exc.error_code == "PLANNER_RATE_LIMITED" else 1.0
                    backoff_seconds = min(
                        4.0,
                        base_backoff * multiplier * (2 ** max(0, session.retries_used - 1)),
                    )
                self._record_log(
                    session,
                    step=step,
                    state=state,
                    action=action_name,
                    status="retrying",
                    details={
                        "error_code": exc.error_code,
                        "error": exc.message,
                        "retry_attempt": session.retries_used,
                        "planning_failures": session.planning_failures,
                        "backoff_seconds": round(backoff_seconds, 3),
                    },
                    on_update=on_update,
                )
                if backoff_seconds > 0.0:
                    time.sleep(backoff_seconds)

    @staticmethod
    def _mutation_key(tool_name: str, arguments: dict[str, Any], rel_path: str | None = None) -> str:
        target_path = rel_path or str(arguments.get("path", "")).strip()
        canonical_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        return f"{target_path}|{tool_name}|{canonical_args}"

    def _record_file_mutation(
        self, session: AgentSession, call: PlannedToolCall, output: dict[str, Any]
    ) -> None:
        """Track modified workspace files, context invalidation, and verification expectations."""
        rel_path = output.get("path")
        if not isinstance(rel_path, str):
            return

        if call.name in _MUTATING_TOOL_NAMES:
            if rel_path not in session.modified_files:
                session.modified_files.append(rel_path)

            session.context_manager.invalidate_path(rel_path)

            prefix = f"{rel_path}|"
            session.completed_mutations = {
                entry for entry in session.completed_mutations if not entry.startswith(prefix)
            }
            session.completed_mutations.add(
                self._mutation_key(call.name, call.arguments, rel_path=rel_path)
            )

        if call.name == "create_file":
            raw_content = call.arguments.get("content")
            expected_sha256 = (
                hashlib.sha256(raw_content.encode("utf-8")).hexdigest()
                if isinstance(raw_content, str)
                else None
            )
            session.file_expectations.append(
                FileExpectation(
                    path=rel_path,
                    action="create_file",
                    expected_min_bytes=output.get("bytes_written"),
                    expected_sha256=expected_sha256,
                )
            )
        elif call.name == "edit_file":
            replacement = call.arguments.get("replacement")
            session.file_expectations.append(
                FileExpectation(
                    path=rel_path,
                    action="edit_file",
                    expected_substring=replacement if isinstance(replacement, str) else None,
                )
            )
        elif call.name == "delete_file":
            session.file_expectations.append(
                FileExpectation(path=rel_path, action="delete_file")
            )

    def _get_tool_risk_level(self, tool_name: str) -> str:
        try:
            return self.tool_registry.get(tool_name).risk_level.value
        except KeyError:
            return RiskLevel.HIGH.value

    @staticmethod
    def _tool_rationale(call: PlannedToolCall) -> str:
        if call.rationale and call.rationale.strip():
            return call.rationale.strip()
        return _DEFAULT_TOOL_RATIONALES.get(
            call.name, f"Execute tool '{call.name}' for the current step."
        )

    def _try_cached_read(
        self, session: AgentSession, call: PlannedToolCall
    ) -> dict[str, Any] | None:
        if call.name != "read_file":
            return None
        try:
            tool = self.tool_registry.get("read_file")
            validated = tool.validate_args(call.arguments)
        except (KeyError, DevPilotError):
            return None
        return session.context_manager.get_cached_read(
            path=getattr(validated, "path"),
            start_line=getattr(validated, "start_line", 1),
            end_line=getattr(validated, "end_line", None),
            security_policy=self.security_policy,
            workspace_backend=self.workspace_backend,
        )

    def _execute_tool_call(
        self,
        session: AgentSession,
        call: PlannedToolCall,
        *,
        step: int,
        pre_approved: bool = False,
        on_update: SessionUpdateCallback | None = None,
    ) -> tuple[ToolObservation | None, dict[str, Any] | None]:
        """Execute one tool call via duplicate guard, read cache, SecurityPolicy, and ToolRegistry."""
        rationale = self._tool_rationale(call)

        if call.name in _MUTATING_TOOL_NAMES:
            mutation_key = self._mutation_key(call.name, call.arguments)
            if mutation_key in session.completed_mutations:
                msg = (
                    f"Operation '{call.name}' with identical arguments has already completed "
                    "for this file; skipping duplicate execution."
                )
                self._record_log(
                    session,
                    step=step,
                    state=AgentState.EXECUTING,
                    action=f"tool:{call.name}",
                    status="skipped_duplicate",
                    details={
                        "rationale": rationale,
                        "arguments": call.arguments,
                        "error_code": "DUPLICATE_OPERATION_PREVENTED",
                        "message": msg,
                    },
                    on_update=on_update,
                )
                return (
                    ToolObservation(
                        tool_name=call.name,
                        call_id=call.call_id,
                        arguments=call.arguments,
                        success=False,
                        error_code="DUPLICATE_OPERATION_PREVENTED",
                        error_message=msg,
                    ),
                    None,
                )

        cached_output = self._try_cached_read(session, call)
        if cached_output is not None:
            self._record_log(
                session,
                step=step,
                state=AgentState.EXECUTING,
                action=f"tool:{call.name}",
                status="cached_unchanged",
                details={
                    "rationale": rationale,
                    "arguments": call.arguments,
                    "result": cached_output,
                    "message": cached_output.get("note"),
                },
                on_update=on_update,
            )
            return (
                ToolObservation(
                    tool_name=call.name,
                    call_id=call.call_id,
                    arguments=call.arguments,
                    success=True,
                    output=cached_output,
                ),
                None,
            )

        approved = pre_approved
        while True:
            try:
                output = self.tool_registry.execute(
                    call.name,
                    call.arguments,
                    security_policy=self.security_policy,
                    approved=approved,
                )
                if call.name == "read_file":
                    session.context_manager.record_read(
                        output,
                        requested_end_line=call.arguments.get("end_line"),
                        step=step,
                        security_policy=self.security_policy,
                        workspace_backend=self.workspace_backend,
                    )
                elif call.name == "list_files":
                    session.context_manager.record_listing(output)
                self._record_file_mutation(session, call, output)

                self._record_log(
                    session,
                    step=step,
                    state=AgentState.EXECUTING,
                    action=f"tool:{call.name}",
                    status="succeeded",
                    details={
                        "rationale": rationale,
                        "arguments": call.arguments,
                        "result": output,
                        "result_keys": sorted(output.keys()),
                    },
                    on_update=on_update,
                )
                return (
                    ToolObservation(
                        tool_name=call.name,
                        call_id=call.call_id,
                        arguments=call.arguments,
                        success=True,
                        output=output,
                    ),
                    None,
                )
            except ApprovalRequiredError as exc:
                if not approved and self.approval_handler is not None:
                    if self.approval_handler(call.name, call.arguments):
                        approved = True
                        self._record_log(
                            session,
                            step=step,
                            state=AgentState.EXECUTING,
                            action=f"approval:{call.name}",
                            status="approved",
                            details={"rationale": rationale, "arguments": call.arguments},
                            on_update=on_update,
                        )
                        continue

                approval_id = uuid4().hex
                pending = {
                    "approval_id": approval_id,
                    "tool": call.name,
                    "risk_level": self._get_tool_risk_level(call.name),
                    "arguments": self._sanitize_value(call.arguments),
                    "message": self._sanitize_text(exc.message),
                }
                self._record_log(
                    session,
                    step=step,
                    state=AgentState.AWAITING_APPROVAL,
                    action=f"tool:{call.name}",
                    status="awaiting_approval",
                    details={
                        "approval_id": approval_id,
                        "rationale": rationale,
                        "arguments": call.arguments,
                        "message": exc.message,
                    },
                    on_update=on_update,
                )
                return None, pending
            except DevPilotError as exc:
                sanitized_msg = self._sanitize_text(exc.message)
                self._record_log(
                    session,
                    step=step,
                    state=AgentState.EXECUTING,
                    action=f"tool:{call.name}",
                    status="error",
                    details={
                        "rationale": rationale,
                        "arguments": call.arguments,
                        "error_code": exc.error_code,
                        "message": sanitized_msg,
                    },
                    on_update=on_update,
                )
                return (
                    ToolObservation(
                        tool_name=call.name,
                        call_id=call.call_id,
                        arguments=call.arguments,
                        success=False,
                        error_code=exc.error_code,
                        error_message=sanitized_msg,
                    ),
                    None,
                )

    def _maybe_replan(
        self,
        session: AgentSession,
        *,
        planner: AgentPlanner,
        tools_metadata: list[ToolMetadata],
        failure_reason: str,
        on_update: SessionUpdateCallback | None = None,
    ) -> None:
        """Adapt the execution plan when a structural tool or policy error invalidates assumptions."""
        assert session.plan is not None
        try:
            revised = self._call_with_retry(
                session,
                lambda: planner.replan(
                    objective=session.objective,
                    previous_plan=session.plan,
                    failure_reason=failure_reason,
                    context_summary=session.context_manager.summarize_context(),
                    tools=tools_metadata,
                ),
                action_name="replan",
                step=session.steps_executed,
                state=AgentState.PLANNING,
                on_update=on_update,
            )
        except PlannerError:
            return

        session.plan = revised
        self._record_log(
            session,
            step=session.steps_executed,
            state=AgentState.PLANNING,
            action="replan",
            status="replanned",
            details={
                "revision": revised.revision,
                "reason": revised.replan_reason or failure_reason,
                "summary": revised.summary,
                "steps": revised.steps,
            },
            on_update=on_update,
        )
        steps_text = "\n".join(f"- {s}" for s in revised.steps) or "- Inspect and adapt"
        updated_anchor_text = (
            f"Objective: {session.objective}\n\n"
            f"Revised Execution Plan (Revision {revised.revision}: {revised.summary}):\n"
            f"Reason for replan: {revised.replan_reason or failure_reason}\n"
            f"{steps_text}\n\n"
            "Continue executing using the available tools."
        )
        if session.history:
            session.history[0] = ConversationMessage(role="user", text=updated_anchor_text)
        else:
            session.history.append(ConversationMessage(role="user", text=updated_anchor_text))

    def _process_tool_calls(
        self,
        session: AgentSession,
        calls: list[PlannedToolCall],
        *,
        planner: AgentPlanner | None = None,
        tools_metadata: list[ToolMetadata] | None = None,
        initial_observations: list[ToolObservation] | None = None,
        first_call_approved: bool = False,
        on_update: SessionUpdateCallback | None = None,
    ) -> bool:
        """Process a turn's tool calls. Returns True if execution may continue."""
        observations = list(initial_observations or [])
        conflicts = session.context_manager.find_parallel_mutation_conflicts(calls)
        replan_trigger_reason: str | None = None

        for idx, call in enumerate(calls):
            if idx in conflicts:
                conflict_msg = (
                    f"Skipped conflicting parallel mutation '{call.name}' on '{call.arguments.get('path')}'; "
                    "execute mutations to the same file sequentially."
                )
                self._record_log(
                    session,
                    step=session.steps_executed,
                    state=AgentState.EXECUTING,
                    action=f"tool:{call.name}",
                    status="skipped_parallel_conflict",
                    details={
                        "arguments": call.arguments,
                        "error_code": "PARALLEL_MUTATION_CONFLICT",
                        "message": conflict_msg,
                    },
                    on_update=on_update,
                )
                observations.append(
                    ToolObservation(
                        tool_name=call.name,
                        call_id=call.call_id,
                        arguments=call.arguments,
                        success=False,
                        error_code="PARALLEL_MUTATION_CONFLICT",
                        error_message=conflict_msg,
                    )
                )
                session.retries_used += 1
                if session.retries_used > session.max_retries:
                    session.status = AgentState.FAILED
                    session.error = conflict_msg
                    session.stop_reason = conflict_msg
                    return False
                continue

            observation, pending = self._execute_tool_call(
                session,
                call,
                step=session.steps_executed,
                pre_approved=(first_call_approved and idx == 0),
                on_update=on_update,
            )
            if pending is not None:
                session.status = AgentState.AWAITING_APPROVAL
                session.pending_approval = pending
                session.pending_call = call
                session.pending_remaining_calls = list(calls[idx + 1 :])
                session.pending_observations = observations
                session.stop_reason = (
                    f"Paused awaiting explicit approval for high-risk tool '{call.name}'."
                )
                self._emit_update(session, on_update)
                return False

            assert observation is not None
            observations.append(observation)

            if not observation.success:
                session.retries_used += 1
                if session.retries_used > session.max_retries:
                    err_msg = (
                        f"Exceeded maximum retries ({session.max_retries}). "
                        f"Last tool error: {observation.error_message}"
                    )
                    session.status = AgentState.FAILED
                    session.error = err_msg
                    session.stop_reason = err_msg
                    self._record_log(
                        session,
                        step=session.steps_executed,
                        state=AgentState.FAILED,
                        action="retry_limit_exceeded",
                        status="failed",
                        details={"retries_used": session.retries_used},
                        on_update=on_update,
                    )
                    return False

                if observation.error_code in _REPLAN_ERROR_CODES:
                    replan_trigger_reason = observation.error_message or observation.error_code

        session.history.append(ConversationMessage(role="tool", tool_results=observations))

        if (
            replan_trigger_reason
            and planner is not None
            and tools_metadata is not None
            and session.steps_executed < session.max_steps
        ):
            self._maybe_replan(
                session,
                planner=planner,
                tools_metadata=tools_metadata,
                failure_reason=replan_trigger_reason,
                on_update=on_update,
            )

        return True

    def _verify_and_finalize(
        self,
        session: AgentSession,
        *,
        proposed_summary: str,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Verify workspace filesystem state and objective deliverables independently."""
        session.status = AgentState.VERIFYING
        self._record_log(
            session,
            step=session.steps_executed,
            state=AgentState.VERIFYING,
            action="verify_workspace",
            status="started",
            details={"expectations_checked": len(session.file_expectations)},
            on_update=on_update,
        )

        observed_paths: list[str] = []
        observed_directories: list[str] = []
        for entry in session.execution_log:
            if entry.status not in {"succeeded", "cached_unchanged"}:
                continue
            args = entry.details.get("arguments") or {}
            res = entry.details.get("result") or {}
            if entry.action == "tool:read_file":
                path_val = res.get("path") or args.get("path")
                if isinstance(path_val, str) and path_val not in observed_paths:
                    observed_paths.append(path_val)
            elif entry.action == "tool:list_files":
                dir_val = res.get("directory") or args.get("directory")
                if isinstance(dir_val, str) and dir_val != "." and dir_val not in observed_directories:
                    observed_directories.append(dir_val)
                for item in res.get("entries") or []:
                    if isinstance(item, dict) and item.get("type") == "file":
                        p = item.get("path")
                        if isinstance(p, str) and p not in observed_paths:
                            observed_paths.append(p)

        verification = ObjectiveVerifier(
            objective=session.objective,
            security_policy=self.security_policy,
            expectations=session.file_expectations,
            modified_files=session.modified_files,
            expected_outcomes=session.plan.expected_outcomes if session.plan else [],
            plan_summary=session.plan.summary if session.plan else "",
            plan_steps=session.plan.steps if session.plan else [],
            observed_paths=observed_paths,
            observed_directories=observed_directories,
            workspace_backend=self.workspace_backend,
        ).verify()
        session.verification_results = [verification]

        if verification.status != VerificationStatus.PASSED:
            session.status = AgentState.FAILED
            session.verified = False
            session.error = verification.summary
            session.stop_reason = (
                verification.evidence[0] if verification.evidence else verification.summary
            )
            session.final_summary = None
            self._record_log(
                session,
                step=session.steps_executed,
                state=AgentState.FAILED,
                action="verify_workspace",
                status=verification.status.value,
                details={
                    "summary": verification.summary,
                    "evidence": verification.evidence,
                },
                on_update=on_update,
            )
            return session

        session.status = AgentState.COMPLETED
        session.verified = True
        session.final_summary = self._sanitize_text(proposed_summary)
        session.stop_reason = verification.summary
        self._record_log(
            session,
            step=session.steps_executed,
            state=AgentState.COMPLETED,
            action="verify_workspace",
            status="passed",
            details={
                "summary": verification.summary,
                "evidence": verification.evidence,
                "modified_files": session.modified_files,
            },
            on_update=on_update,
        )
        return session

    def _run_one_turn(
        self,
        session: AgentSession,
        *,
        planner: AgentPlanner,
        tools_metadata: list[ToolMetadata],
        on_update: SessionUpdateCallback | None = None,
    ) -> bool:
        """Execute a single planner turn and its tool calls. Returns True if execution continues."""
        assert session.plan is not None
        session.steps_executed += 1
        bounded_history = session.context_manager.build_bounded_history(session.history)
        try:
            turn = self._call_with_retry(
                session,
                lambda: planner.next_turn(
                    objective=session.objective,
                    plan=session.plan,
                    history=bounded_history,
                    tools=tools_metadata,
                ),
                action_name="planner_turn",
                step=session.steps_executed,
                state=AgentState.EXECUTING,
                on_update=on_update,
            )
        except PlannerError as exc:
            session.status = AgentState.FAILED
            session.error = self._sanitize_text(exc.message)
            session.stop_reason = session.error
            self._emit_update(session, on_update)
            return False

        assert isinstance(turn, PlannerTurn)
        if turn.revised_plan is not None:
            session.plan = turn.revised_plan
            self._record_log(
                session,
                step=session.steps_executed,
                state=AgentState.PLANNING,
                action="replan",
                status="replanned",
                details={
                    "revision": turn.revised_plan.revision,
                    "reason": turn.revised_plan.replan_reason,
                    "summary": turn.revised_plan.summary,
                },
                on_update=on_update,
            )

        intent_summary = turn.reasoning_summary or turn.thought
        if intent_summary and turn.tool_calls:
            self._record_log(
                session,
                step=session.steps_executed,
                state=AgentState.EXECUTING,
                action="step_intent",
                status="planned",
                details={"summary": intent_summary},
                on_update=on_update,
            )

        model_msg = ConversationMessage(
            role="model",
            text=intent_summary,
            tool_calls=turn.tool_calls,
            raw_model_content=turn.raw_model_content,
            raw_model_content_payload=turn.raw_model_content_payload,
        )
        session.history.append(model_msg)
        diag_source = model_msg.raw_model_content or model_msg.raw_model_content_payload
        msg_parts = count_content_parts(diag_source) if diag_source is not None else len(turn.tool_calls)
        msg_fc, msg_signed = summarize_content_signatures(diag_source)
        logger.info(
            "Stage B ConversationMessage appended: run_id=%s contents=1 parts=%d "
            "function_call_parts=%d signed_fc_parts=%d raw_present=%s payload_present=%s",
            session.run_id,
            msg_parts,
            msg_fc,
            msg_signed,
            model_msg.raw_model_content is not None,
            model_msg.raw_model_content_payload is not None,
        )

        if turn.is_complete or not turn.tool_calls:
            proposed = (
                turn.final_answer
                or turn.reasoning_summary
                or turn.thought
                or "Objective completed."
            )
            self._verify_and_finalize(
                session,
                proposed_summary=proposed,
                on_update=on_update,
            )
            return False

        return self._process_tool_calls(
            session,
            turn.tool_calls,
            planner=planner,
            tools_metadata=tools_metadata,
            on_update=on_update,
        )

    def _fail_max_steps(
        self,
        session: AgentSession,
        *,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        limit_msg = f"Reached maximum agent step limit ({session.max_steps})."
        session.status = AgentState.FAILED
        session.error = limit_msg
        session.stop_reason = limit_msg
        self._record_log(
            session,
            step=session.steps_executed,
            state=AgentState.FAILED,
            action="max_steps_reached",
            status="failed",
            details={"max_steps": session.max_steps},
            on_update=on_update,
        )
        return session

    def _execute_loop(
        self,
        session: AgentSession,
        *,
        planner: AgentPlanner,
        tools_metadata: list[ToolMetadata],
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Run the bounded step-by-step execution loop until completion, pause, or failure."""
        assert session.plan is not None
        session.status = AgentState.EXECUTING
        self._emit_update(session, on_update)

        while session.steps_executed < session.max_steps:
            should_continue = self._run_one_turn(
                session,
                planner=planner,
                tools_metadata=tools_metadata,
                on_update=on_update,
            )
            if not should_continue:
                return session

        return self._fail_max_steps(session, on_update=on_update)

    def _validate_session_workspace(self, session: AgentSession) -> None:
        """Bind or verify a session against this orchestrator's active workspace label."""
        active_root = self.workspace_backend.workspace_label
        if session.workspace_root is None:
            session.workspace_root = active_root
        elif session.workspace_root != active_root:
            raise DevPilotError(
                "Run is bound to a different workspace and cannot operate in the current workspace.",
                error_code="WORKSPACE_MISMATCH",
                status_code=409,
            )

    def _prepare_plan_phase(
        self,
        session: AgentSession,
        *,
        planner: AgentPlanner,
        tools_metadata: list[ToolMetadata],
        on_update: SessionUpdateCallback | None = None,
    ) -> bool:
        """Execute initial planning step and initialize session history."""
        session.status = AgentState.PLANNING
        self._record_log(
            session,
            step=0,
            state=AgentState.PLANNING,
            action="create_plan",
            status="started",
            details={"objective": session.objective},
            on_update=on_update,
        )

        workspace_context = self._gather_initial_workspace_context(session)

        try:
            plan = self._call_with_retry(
                session,
                lambda: self._invoke_create_plan(
                    planner,
                    objective=session.objective,
                    tools=tools_metadata,
                    workspace_context=workspace_context,
                ),
                action_name="create_plan",
                step=0,
                state=AgentState.PLANNING,
                on_update=on_update,
            )
        except PlannerError as exc:
            session.status = AgentState.FAILED
            session.error = self._sanitize_text(exc.message)
            session.stop_reason = session.error
            self._emit_update(session, on_update)
            return False

        session.plan = plan
        self._record_log(
            session,
            step=0,
            state=AgentState.PLANNING,
            action="create_plan",
            status="succeeded",
            details={
                "summary": plan.summary,
                "steps": plan.steps,
                "missing_information": plan.missing_information,
                "expected_outcomes": plan.expected_outcomes,
                "revision": plan.revision,
                "planned_steps": len(plan.steps),
            },
            on_update=on_update,
        )

        plan_steps_text = "\n".join(f"- {s}" for s in plan.steps) or "- Inspect and execute"
        context_block = f"\nInitial Workspace:\n{workspace_context}\n" if workspace_context else ""
        session.history = [
            ConversationMessage(
                role="user",
                text=(
                    f"Objective: {session.objective}\n"
                    f"{context_block}\n"
                    f"Execution Plan ({plan.summary}):\n{plan_steps_text}\n\n"
                    "Begin executing using the available tools."
                ),
            )
        ]
        session.status = AgentState.EXECUTING
        self._emit_update(session, on_update)
        return True

    def run_session(
        self,
        session: AgentSession,
        *,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Execute a prepared AgentSession from PLANNING through verification."""
        self._validate_session_workspace(session)
        planner = self._resolve_planner()
        tools_metadata = self.tool_registry.list_metadata()
        if not self._prepare_plan_phase(
            session,
            planner=planner,
            tools_metadata=tools_metadata,
            on_update=on_update,
        ):
            return session
        return self._execute_loop(
            session,
            planner=planner,
            tools_metadata=tools_metadata,
            on_update=on_update,
        )

    def step_session(
        self,
        session: AgentSession,
        *,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Advance a stateless/serverless AgentSession by at most one bounded step."""
        self._validate_session_workspace(session)
        if session.status in {
            AgentState.COMPLETED,
            AgentState.FAILED,
            AgentState.INTERRUPTED,
            AgentState.AWAITING_APPROVAL,
        }:
            return session

        planner = self._resolve_planner()
        tools_metadata = self.tool_registry.list_metadata()

        if session.status == AgentState.PENDING or session.plan is None:
            self._prepare_plan_phase(
                session,
                planner=planner,
                tools_metadata=tools_metadata,
                on_update=on_update,
            )
            return session

        if session.steps_executed >= session.max_steps:
            return self._fail_max_steps(session, on_update=on_update)

        self._run_one_turn(
            session,
            planner=planner,
            tools_metadata=tools_metadata,
            on_update=on_update,
        )
        return session

    def start_session(
        self,
        objective: str,
        *,
        run_id: str | None = None,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Create and run a new AgentSession for a natural-language objective."""
        cleaned_objective = objective.strip()
        if not cleaned_objective:
            raise ToolValidationError("Engineering objective must not be empty.")
        self._resolve_planner()
        session = AgentSession(
            run_id=run_id or uuid4().hex,
            objective=cleaned_objective,
            workspace_root=self.workspace_backend.workspace_label,
            max_steps=self.max_steps,
            max_retries=self.max_retries,
            max_consecutive_planning_failures=self.max_consecutive_planning_failures,
        )
        return self.run_session(session, on_update=on_update)

    def resume_session(
        self,
        session: AgentSession,
        *,
        approval_id: str,
        decision: Literal["approve", "reject"],
        reason: str | None = None,
        continue_loop: bool = True,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Resume or halt a paused session after explicit user approval or rejection."""
        self._validate_session_workspace(session)
        if approval_id in session.consumed_approval_ids:
            raise DevPilotError(
                "Approval token has already been used.",
                error_code="APPROVAL_ALREADY_USED",
                status_code=409,
            )

        if session.status != AgentState.AWAITING_APPROVAL or session.pending_approval is None:
            raise DevPilotError(
                "Run is not awaiting approval.",
                error_code="INVALID_RUN_STATE",
                status_code=409,
            )

        expected_id = session.pending_approval.get("approval_id")
        if approval_id != expected_id:
            raise DevPilotError(
                "Approval token does not match the pending operation.",
                error_code="APPROVAL_MISMATCH",
                status_code=409,
            )

        pending_call = session.pending_call
        if pending_call is None:
            raise DevPilotError(
                "No pending tool call stored for this approval request.",
                error_code="INVALID_RUN_STATE",
                status_code=409,
            )

        session.consumed_approval_ids.add(approval_id)

        if decision == "reject":
            cleaned_reason = (reason or "").strip()
            msg = f"High-risk tool '{pending_call.name}' was rejected by user."
            if cleaned_reason:
                msg = f"{msg} Reason: {cleaned_reason}"
            session.pending_approval = None
            session.pending_call = None
            session.pending_remaining_calls = []
            session.pending_observations = []
            session.status = AgentState.FAILED
            session.error = self._sanitize_text(msg)
            session.stop_reason = session.error
            self._record_log(
                session,
                step=session.steps_executed,
                state=AgentState.FAILED,
                action=f"approval:{pending_call.name}",
                status="rejected",
                details={"message": msg},
                on_update=on_update,
            )
            return session

        planner = self._resolve_planner()
        tools_metadata = self.tool_registry.list_metadata()
        remaining = list(session.pending_remaining_calls)
        prior_observations = list(session.pending_observations)

        session.pending_approval = None
        session.pending_call = None
        session.pending_remaining_calls = []
        session.pending_observations = []
        session.status = AgentState.EXECUTING

        self._record_log(
            session,
            step=session.steps_executed,
            state=AgentState.EXECUTING,
            action=f"approval:{pending_call.name}",
            status="approved",
            details={"arguments": pending_call.arguments},
            on_update=on_update,
        )

        should_continue = self._process_tool_calls(
            session,
            [pending_call, *remaining],
            planner=planner,
            tools_metadata=tools_metadata,
            initial_observations=prior_observations,
            first_call_approved=True,
            on_update=on_update,
        )
        if not should_continue or not continue_loop:
            return session

        return self._execute_loop(
            session,
            planner=planner,
            tools_metadata=tools_metadata,
            on_update=on_update,
        )

    def run(
        self,
        objective: str,
        *,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentRunResult:
        """Execute a natural-language engineering objective in a bounded loop."""
        session = self.start_session(objective, on_update=on_update)
        return session.to_result()
