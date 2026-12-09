"""Central DevPilot agent orchestrator implementing a bounded multi-step loop."""

from collections.abc import Callable
from datetime import datetime, timezone
from enum import StrEnum
import logging
from typing import Any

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
from app.security.policy import SecurityPolicy, redact_secrets
from app.tools.registry import ToolMetadata, ToolRegistry

logger = logging.getLogger("devpilot.agent")

ApprovalHandler = Callable[[str, dict[str, Any]], bool]


class AgentState(StrEnum):
    """Lifecycle states of an autonomous engineering run."""

    PENDING = "pending"
    PLANNING = "planning"
    EXECUTING = "executing"
    AWAITING_APPROVAL = "awaiting_approval"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"


class ExecutionLogEntry(BaseModel):
    """Structured audit record for a single orchestrator step."""

    step: int = Field(ge=0)
    state: AgentState
    action: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AgentRunResult(BaseModel):
    """Outcome and audit trail of a completed or halted agent run."""

    objective: str
    status: AgentState
    plan: ExecutionPlan | None = None
    final_summary: str | None = None
    steps_executed: int = Field(default=0, ge=0)
    retries_used: int = Field(default=0, ge=0)
    execution_log: list[ExecutionLogEntry] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    error: str | None = None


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
        self._secret_tuple: tuple[str, ...] = (
            (settings.gemini_api_key.get_secret_value(),)
            if settings.is_gemini_configured and settings.gemini_api_key
            else ()
        )

    def _sanitize_text(self, value: str) -> str:
        return redact_secrets(value, extra_secrets=self._secret_tuple)

    def _sanitize_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._sanitize_text(value)
        if isinstance(value, dict):
            return {k: self._sanitize_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._sanitize_value(item) for item in value]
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

    def _record_log(
        self,
        execution_log: list[ExecutionLogEntry],
        *,
        step: int,
        state: AgentState,
        action: str,
        status: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        sanitized_details = self._sanitize_value(details or {})
        entry = ExecutionLogEntry(
            step=step,
            state=state,
            action=action,
            status=status,
            details=sanitized_details,
        )
        execution_log.append(entry)
        logger.info(
            "Agent step=%d state=%s action=%s status=%s",
            step,
            state.value,
            action,
            status,
        )

    def _call_with_retry(
        self,
        operation: Callable[[], Any],
        *,
        action_name: str,
        step: int,
        state: AgentState,
        retries_used: int,
        execution_log: list[ExecutionLogEntry],
    ) -> tuple[Any, int]:
        """Run a planner call with bounded retries on PlannerError."""
        while True:
            try:
                return operation(), retries_used
            except PlannerError as exc:
                if retries_used >= self.max_retries:
                    self._record_log(
                        execution_log,
                        step=step,
                        state=AgentState.FAILED,
                        action=action_name,
                        status="failed",
                        details={"error": exc.message, "retries_used": retries_used},
                    )
                    raise
                retries_used += 1
                self._record_log(
                    execution_log,
                    step=step,
                    state=state,
                    action=action_name,
                    status="retrying",
                    details={"error": exc.message, "retry_attempt": retries_used},
                )

    def _execute_tool_call(
        self,
        call: PlannedToolCall,
        *,
        step: int,
        execution_log: list[ExecutionLogEntry],
        modified_files: list[str],
    ) -> tuple[ToolObservation | None, dict[str, Any] | None]:
        """Execute one tool call via SecurityPolicy and ToolRegistry.

        Returns (observation, pending_approval). If pending_approval is non-None,
        execution must pause in AWAITING_APPROVAL.
        """
        approved = False
        while True:
            try:
                output = self.tool_registry.execute(
                    call.name,
                    call.arguments,
                    security_policy=self.security_policy,
                    approved=approved,
                )
                if call.name in {"create_file", "edit_file"} and isinstance(
                    output.get("path"), str
                ):
                    rel_path = output["path"]
                    if rel_path not in modified_files:
                        modified_files.append(rel_path)

                self._record_log(
                    execution_log,
                    step=step,
                    state=AgentState.EXECUTING,
                    action=f"tool:{call.name}",
                    status="succeeded",
                    details={
                        "arguments": call.arguments,
                        "result_keys": sorted(output.keys()),
                    },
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
                            execution_log,
                            step=step,
                            state=AgentState.EXECUTING,
                            action=f"approval:{call.name}",
                            status="approved",
                        )
                        continue

                pending = {
                    "tool": call.name,
                    "arguments": call.arguments,
                    "message": exc.message,
                }
                self._record_log(
                    execution_log,
                    step=step,
                    state=AgentState.AWAITING_APPROVAL,
                    action=f"tool:{call.name}",
                    status="awaiting_approval",
                    details={"message": exc.message},
                )
                return None, pending
            except DevPilotError as exc:
                sanitized_msg = self._sanitize_text(exc.message)
                self._record_log(
                    execution_log,
                    step=step,
                    state=AgentState.EXECUTING,
                    action=f"tool:{call.name}",
                    status="error",
                    details={
                        "error_code": exc.error_code,
                        "message": sanitized_msg,
                    },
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

    def run(self, objective: str) -> AgentRunResult:
        """Execute a natural-language engineering objective in a bounded loop."""
        cleaned_objective = objective.strip()
        if not cleaned_objective:
            raise ToolValidationError("Engineering objective must not be empty.")

        planner = self._resolve_planner()
        tools_metadata: list[ToolMetadata] = self.tool_registry.list_metadata()
        execution_log: list[ExecutionLogEntry] = []
        modified_files: list[str] = []
        retries_used = 0
        steps_executed = 0

        self._record_log(
            execution_log,
            step=0,
            state=AgentState.PLANNING,
            action="create_plan",
            status="started",
            details={"objective": cleaned_objective},
        )

        try:
            plan, retries_used = self._call_with_retry(
                lambda: planner.create_plan(
                    objective=cleaned_objective, tools=tools_metadata
                ),
                action_name="create_plan",
                step=0,
                state=AgentState.PLANNING,
                retries_used=retries_used,
                execution_log=execution_log,
            )
        except PlannerError as exc:
            return AgentRunResult(
                objective=cleaned_objective,
                status=AgentState.FAILED,
                steps_executed=0,
                retries_used=retries_used,
                execution_log=execution_log,
                error=self._sanitize_text(exc.message),
            )

        self._record_log(
            execution_log,
            step=0,
            state=AgentState.PLANNING,
            action="create_plan",
            status="succeeded",
            details={"summary": plan.summary, "planned_steps": len(plan.steps)},
        )

        plan_steps_text = "\n".join(f"- {s}" for s in plan.steps) or "- Inspect and execute"
        history: list[ConversationMessage] = [
            ConversationMessage(
                role="user",
                text=(
                    f"Objective: {cleaned_objective}\n\n"
                    f"Execution Plan ({plan.summary}):\n{plan_steps_text}\n\n"
                    "Begin executing using the available tools."
                ),
            )
        ]

        while steps_executed < self.max_steps:
            steps_executed += 1
            try:
                turn, retries_used = self._call_with_retry(
                    lambda: planner.next_turn(
                        objective=cleaned_objective,
                        plan=plan,
                        history=history,
                        tools=tools_metadata,
                    ),
                    action_name="planner_turn",
                    step=steps_executed,
                    state=AgentState.EXECUTING,
                    retries_used=retries_used,
                    execution_log=execution_log,
                )
            except PlannerError as exc:
                return AgentRunResult(
                    objective=cleaned_objective,
                    status=AgentState.FAILED,
                    plan=plan,
                    steps_executed=steps_executed,
                    retries_used=retries_used,
                    execution_log=execution_log,
                    modified_files=modified_files,
                    error=self._sanitize_text(exc.message),
                )

            assert isinstance(turn, PlannerTurn)
            history.append(
                ConversationMessage(
                    role="model",
                    text=turn.thought,
                    tool_calls=turn.tool_calls,
                    raw_model_content=turn.raw_model_content,
                )
            )

            if turn.is_complete or not turn.tool_calls:
                summary = self._sanitize_text(
                    turn.final_answer or turn.thought or "Objective completed."
                )
                self._record_log(
                    execution_log,
                    step=steps_executed,
                    state=AgentState.COMPLETED,
                    action="complete",
                    status="succeeded",
                    details={"modified_files": modified_files},
                )
                return AgentRunResult(
                    objective=cleaned_objective,
                    status=AgentState.COMPLETED,
                    plan=plan,
                    final_summary=summary,
                    steps_executed=steps_executed,
                    retries_used=retries_used,
                    execution_log=execution_log,
                    modified_files=modified_files,
                )

            observations: list[ToolObservation] = []
            for call in turn.tool_calls:
                observation, pending = self._execute_tool_call(
                    call,
                    step=steps_executed,
                    execution_log=execution_log,
                    modified_files=modified_files,
                )
                if pending is not None:
                    return AgentRunResult(
                        objective=cleaned_objective,
                        status=AgentState.AWAITING_APPROVAL,
                        plan=plan,
                        steps_executed=steps_executed,
                        retries_used=retries_used,
                        execution_log=execution_log,
                        modified_files=modified_files,
                        pending_approval=pending,
                    )
                assert observation is not None
                observations.append(observation)

                if not observation.success:
                    retries_used += 1
                    if retries_used > self.max_retries:
                        err_msg = (
                            f"Exceeded maximum retries ({self.max_retries}). "
                            f"Last tool error: {observation.error_message}"
                        )
                        self._record_log(
                            execution_log,
                            step=steps_executed,
                            state=AgentState.FAILED,
                            action="retry_limit_exceeded",
                            status="failed",
                            details={"retries_used": retries_used},
                        )
                        return AgentRunResult(
                            objective=cleaned_objective,
                            status=AgentState.FAILED,
                            plan=plan,
                            steps_executed=steps_executed,
                            retries_used=retries_used,
                            execution_log=execution_log,
                            modified_files=modified_files,
                            error=err_msg,
                        )

            history.append(ConversationMessage(role="tool", tool_results=observations))

        limit_error = f"Reached maximum agent step limit ({self.max_steps})."
        self._record_log(
            execution_log,
            step=steps_executed,
            state=AgentState.FAILED,
            action="max_steps_reached",
            status="failed",
            details={"max_steps": self.max_steps},
        )
        return AgentRunResult(
            objective=cleaned_objective,
            status=AgentState.FAILED,
            plan=plan,
            steps_executed=steps_executed,
            retries_used=retries_used,
            execution_log=execution_log,
            modified_files=modified_files,
            error=limit_error,
        )
