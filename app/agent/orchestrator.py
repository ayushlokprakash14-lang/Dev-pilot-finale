"""Central DevPilot agent orchestrator implementing a bounded, verifiable loop."""

from collections.abc import Callable
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import json
import logging
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.agent.llm import (
    AgentPlanner,
    ConversationMessage,
    ExecutionPlan,
    GeminiPlanner,
    PlannedToolCall,
    PlannerTurn,
    ToolObservation,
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
from app.tools.registry import ToolMetadata, ToolRegistry
from app.verification import (
    FileExpectation,
    VerificationResult,
    VerificationStatus,
    WorkspaceFileVerifier,
)

logger = logging.getLogger("devpilot.agent")

ApprovalHandler = Callable[[str, dict[str, Any]], bool]
_MUTATING_TOOL_NAMES: frozenset[str] = frozenset({"create_file", "edit_file", "delete_file"})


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
    status: AgentState
    plan: ExecutionPlan | None = None
    final_summary: str | None = None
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
    status: AgentState = AgentState.PENDING
    plan: ExecutionPlan | None = None
    history: list[ConversationMessage] = Field(default_factory=list)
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
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_result(self) -> AgentRunResult:
        """Build an immutable external snapshot from the session state."""
        return AgentRunResult(
            run_id=self.run_id,
            objective=self.objective,
            status=self.status,
            plan=self.plan.model_copy(deep=True) if self.plan else None,
            final_summary=self.final_summary,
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
    ) -> None:
        self.settings = settings
        self.tool_registry = tool_registry
        self.security_policy = security_policy
        self.planner = planner
        self.approval_handler = approval_handler
        self.max_steps = settings.max_agent_steps
        self.max_retries = settings.max_retries
        self.max_consecutive_planning_failures = settings.max_consecutive_planning_failures
        self._secret_tuple: tuple[str, ...] = (
            (settings.gemini_api_key.get_secret_value(),)
            if settings.is_gemini_configured and settings.gemini_api_key
            else ()
        )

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
                    },
                    on_update=on_update,
                )

    @staticmethod
    def _mutation_key(tool_name: str, arguments: dict[str, Any], rel_path: str | None = None) -> str:
        target_path = rel_path or str(arguments.get("path", "")).strip()
        canonical_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        return f"{target_path}|{tool_name}|{canonical_args}"

    def _record_file_mutation(
        self, session: AgentSession, call: PlannedToolCall, output: dict[str, Any]
    ) -> None:
        """Track modified workspace files, duplicate guards, and disk verification expectations."""
        rel_path = output.get("path")
        if not isinstance(rel_path, str):
            return

        if call.name in _MUTATING_TOOL_NAMES:
            if rel_path not in session.modified_files:
                session.modified_files.append(rel_path)

            # Invalidate prior mutation signatures for this path, then record the latest one.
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

    def _execute_tool_call(
        self,
        session: AgentSession,
        call: PlannedToolCall,
        *,
        step: int,
        pre_approved: bool = False,
        on_update: SessionUpdateCallback | None = None,
    ) -> tuple[ToolObservation | None, dict[str, Any] | None]:
        """Execute one tool call via duplicate guard, SecurityPolicy, and ToolRegistry."""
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
                        "arguments": call.arguments,
                        "error_code": "DUPLICATE_OPERATION_PREVENTED",
                        "message": msg,
                    },
                    on_update=on_update,
                )
                return (
                    ToolObservation(
                        tool_name=call.name,
                        arguments=call.arguments,
                        success=False,
                        error_code="DUPLICATE_OPERATION_PREVENTED",
                        error_message=msg,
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
                self._record_file_mutation(session, call, output)
                self._record_log(
                    session,
                    step=step,
                    state=AgentState.EXECUTING,
                    action=f"tool:{call.name}",
                    status="succeeded",
                    details={
                        "arguments": call.arguments,
                        "result": output,
                        "result_keys": sorted(output.keys()),
                    },
                    on_update=on_update,
                )
                return (
                    ToolObservation(
                        tool_name=call.name,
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
                            details={"arguments": call.arguments},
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
                        "arguments": call.arguments,
                        "error_code": exc.error_code,
                        "message": sanitized_msg,
                    },
                    on_update=on_update,
                )
                return (
                    ToolObservation(
                        tool_name=call.name,
                        arguments=call.arguments,
                        success=False,
                        error_code=exc.error_code,
                        error_message=sanitized_msg,
                    ),
                    None,
                )

    def _process_tool_calls(
        self,
        session: AgentSession,
        calls: list[PlannedToolCall],
        *,
        initial_observations: list[ToolObservation] | None = None,
        first_call_approved: bool = False,
        on_update: SessionUpdateCallback | None = None,
    ) -> bool:
        """Process a turn's tool calls. Returns True if execution may continue."""
        observations = list(initial_observations or [])
        for idx, call in enumerate(calls):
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

        session.history.append(ConversationMessage(role="tool", tool_results=observations))
        return True

    def _verify_and_finalize(
        self,
        session: AgentSession,
        *,
        proposed_summary: str,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Verify workspace filesystem state before marking the run completed."""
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

        verification = WorkspaceFileVerifier(
            security_policy=self.security_policy,
            expectations=session.file_expectations,
        ).verify()
        session.verification_results = [verification]

        if verification.status == VerificationStatus.FAILED:
            session.status = AgentState.FAILED
            session.verified = False
            session.error = verification.summary
            session.final_summary = None
            self._record_log(
                session,
                step=session.steps_executed,
                state=AgentState.FAILED,
                action="verify_workspace",
                status="failed",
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
            session.steps_executed += 1
            try:
                turn = self._call_with_retry(
                    session,
                    lambda: planner.next_turn(
                        objective=session.objective,
                        plan=session.plan,
                        history=session.history,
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
                self._emit_update(session, on_update)
                return session

            assert isinstance(turn, PlannerTurn)
            session.history.append(
                ConversationMessage(
                    role="model",
                    text=turn.thought,
                    tool_calls=turn.tool_calls,
                    raw_model_content=turn.raw_model_content,
                )
            )

            if turn.is_complete or not turn.tool_calls:
                proposed = turn.final_answer or turn.thought or "Objective completed."
                return self._verify_and_finalize(
                    session,
                    proposed_summary=proposed,
                    on_update=on_update,
                )

            should_continue = self._process_tool_calls(
                session,
                turn.tool_calls,
                on_update=on_update,
            )
            if not should_continue:
                return session

        session.status = AgentState.FAILED
        session.error = f"Reached maximum agent step limit ({session.max_steps})."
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

    def run_session(
        self,
        session: AgentSession,
        *,
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Execute a prepared AgentSession from PLANNING through verification."""
        planner = self._resolve_planner()
        tools_metadata = self.tool_registry.list_metadata()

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

        try:
            plan = self._call_with_retry(
                session,
                lambda: planner.create_plan(
                    objective=session.objective, tools=tools_metadata
                ),
                action_name="create_plan",
                step=0,
                state=AgentState.PLANNING,
                on_update=on_update,
            )
        except PlannerError as exc:
            session.status = AgentState.FAILED
            session.error = self._sanitize_text(exc.message)
            self._emit_update(session, on_update)
            return session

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
                "planned_steps": len(plan.steps),
            },
            on_update=on_update,
        )

        plan_steps_text = "\n".join(f"- {s}" for s in plan.steps) or "- Inspect and execute"
        session.history = [
            ConversationMessage(
                role="user",
                text=(
                    f"Objective: {session.objective}\n\n"
                    f"Execution Plan ({plan.summary}):\n{plan_steps_text}\n\n"
                    "Begin executing using the available tools."
                ),
            )
        ]
        return self._execute_loop(
            session,
            planner=planner,
            tools_metadata=tools_metadata,
            on_update=on_update,
        )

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
        on_update: SessionUpdateCallback | None = None,
    ) -> AgentSession:
        """Resume or halt a paused session after explicit user approval or rejection."""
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
            initial_observations=prior_observations,
            first_call_approved=True,
            on_update=on_update,
        )
        if not should_continue:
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
