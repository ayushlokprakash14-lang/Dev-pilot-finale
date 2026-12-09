"""AI planning and reasoning integration using the official Google GenAI SDK."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
import logging
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.models.errors import ConfigurationError, PlannerError
from app.security.policy import redact_secrets
from app.tools.registry import ToolMetadata

logger = logging.getLogger("devpilot.planner")


class ExecutionPlan(BaseModel):
    """Structured plan created before tool execution begins (or revised during recovery)."""

    summary: str = Field(min_length=1)
    steps: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    expected_outcomes: list[str] = Field(default_factory=list)
    revision: int = Field(default=1, ge=1)
    replan_reason: str | None = None


class PlannedToolCall(BaseModel):
    """Single tool invocation requested by the planner."""

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str | None = None


class ToolObservation(BaseModel):
    """Result of executing a single tool call, returned to the planner."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None


class ConversationMessage(BaseModel):
    """Vendor-neutral conversation turn exchanged between orchestrator and planner."""

    role: Literal["user", "model", "tool"]
    text: str | None = None
    tool_calls: list[PlannedToolCall] = Field(default_factory=list)
    tool_results: list[ToolObservation] = Field(default_factory=list)
    raw_model_content: Any = Field(default=None, exclude=True)
    raw_model_content_payload: dict[str, Any] | None = None

    def model_post_init(self, __context: Any) -> None:
        if self.raw_model_content is not None and self.raw_model_content_payload is None:
            model_dump = getattr(self.raw_model_content, "model_dump", None)
            if callable(model_dump):
                try:
                    dumped = model_dump(mode="json", exclude_none=True)
                    if isinstance(dumped, dict):
                        self.raw_model_content_payload = dumped
                except Exception:
                    self.raw_model_content_payload = None


class PlannerTurn(BaseModel):
    """Single reasoning step returned by a planner."""

    thought: str | None = None
    reasoning_summary: str | None = None
    tool_calls: list[PlannedToolCall] = Field(default_factory=list)
    final_answer: str | None = None
    is_complete: bool = False
    revised_plan: ExecutionPlan | None = None
    raw_model_content: Any = Field(default=None, exclude=True)


class AgentPlanner(ABC):
    """Abstract reasoning interface separating AI planning from tool execution."""

    @abstractmethod
    def create_plan(
        self,
        *,
        objective: str,
        tools: list[ToolMetadata],
        workspace_context: str | None = None,
    ) -> ExecutionPlan:
        """Analyze the objective and return a structured execution plan."""

    @abstractmethod
    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        """Decide the next tool call(s) or conclude with a final answer."""

    def replan(
        self,
        *,
        objective: str,
        previous_plan: ExecutionPlan,
        failure_reason: str,
        context_summary: str,
        tools: list[ToolMetadata],
    ) -> ExecutionPlan:
        """Adapt the execution plan when an operation produces unexpected failures."""
        return ExecutionPlan(
            summary=f"Revised plan after failure: {previous_plan.summary}",
            steps=[
                f"Investigate and adjust approach for: {failure_reason}",
                *[s for s in previous_plan.steps[:4]],
            ],
            missing_information=list(previous_plan.missing_information),
            expected_outcomes=list(previous_plan.expected_outcomes),
            revision=previous_plan.revision + 1,
            replan_reason=failure_reason,
        )


class GeminiPlanner(AgentPlanner):
    """Gemini-backed planner implemented with the official google-genai SDK."""

    _PLANNING_SYSTEM_PROMPT = (
        "You are DevPilot, an autonomous software engineering planner. "
        "Break natural-language objectives into logical, dependent steps strictly scoped to the workspace. "
        "Identify missing information that must be inspected before modifying files, "
        "state concrete expected outcomes on disk, and avoid unnecessary steps."
    )

    _REPLAN_SYSTEM_PROMPT = (
        "You are DevPilot, adapting an execution plan after a tool failure or unexpected workspace state. "
        "Read the failure reason and observed workspace context carefully, avoid repeating failed or "
        "already-completed operations, and produce a revised step-by-step plan."
    )

    _EXECUTION_SYSTEM_PROMPT = (
        "You are DevPilot, an autonomous software engineering agent. "
        "Follow the plan step-by-step, inspect unknown files before editing, "
        "avoid re-reading unchanged files already present in conversation context, "
        "never emit conflicting parallel mutations to the same file, "
        "use only the provided tools, respect workspace and approval boundaries, "
        "and only finish once all requested deliverables exist and match the objective. "
        "Provide concise user-facing summaries without exposing private chain-of-thought."
    )

    def __init__(self, *, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.model = settings.gemini_model
        self._secret_tuple = settings.secret_values
        if client is not None:
            self._client = client
        else:
            if not settings.is_gemini_configured or settings.gemini_api_key is None:
                raise ConfigurationError(
                    "Gemini API key is not configured. Set DEVPILOT_GEMINI_API_KEY in environment variables."
                )
            timeout_ms = int(settings.gemini_timeout_seconds * 1000)
            self._client = genai.Client(
                api_key=settings.gemini_api_key.get_secret_value(),
                http_options=types.HttpOptions(timeout=timeout_ms),
            )

    def _sanitize_error(self, exc: Exception) -> str:
        return redact_secrets(str(exc), extra_secrets=self._secret_tuple)

    def _classify_exception(self, exc: Exception) -> tuple[bool, str, str]:
        """Classify upstream SDK errors into (retryable, error_code, safe_message)."""
        sanitized = self._sanitize_error(exc)
        lowered = sanitized.lower()
        status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)

        is_auth_error = (
            isinstance(exc, PermissionError)
            or status_code in (401, 403)
            or any(
                marker in lowered
                for marker in (
                    "401",
                    "403",
                    "unauthorized",
                    "unauthenticated",
                    "permission_denied",
                    "permission denied",
                    "api_key_invalid",
                    "api key not valid",
                    "invalid api key",
                )
            )
        )
        if is_auth_error:
            logger.error("Gemini authentication/permission error: %s", sanitized)
            return (
                False,
                "PLANNER_AUTH_ERROR",
                "Gemini API authentication failed. Verify DEVPILOT_GEMINI_API_KEY.",
            )

        is_quota_exhausted = any(
            marker in lowered
            for marker in (
                "exceeded your current quota",
                "insufficient quota",
                "quota exceeded",
                "billing",
                "free_tier",
            )
        ) and "rate limit" not in lowered
        if is_quota_exhausted:
            logger.error("Gemini quota exhausted: %s", sanitized)
            return (
                False,
                "PLANNER_QUOTA_EXHAUSTED",
                f"Gemini API quota exhausted: {sanitized}",
            )

        is_rate_limit = status_code == 429 or any(
            marker in lowered
            for marker in ("429", "resource_exhausted", "rate limit", "rate_limit", "too many requests", "quota")
        )
        if is_rate_limit:
            logger.warning("Gemini rate limit encountered: %s", sanitized)
            return (
                True,
                "PLANNER_RATE_LIMITED",
                f"Gemini rate limit exceeded: {sanitized}",
            )

        is_bad_request = status_code in (400, 404) or any(
            marker in lowered
            for marker in ("invalid_argument", "model not found", "400 bad request")
        )
        if is_bad_request:
            logger.error("Gemini invalid request error: %s", sanitized)
            return (
                False,
                "PLANNER_BAD_REQUEST",
                f"Gemini rejected the request configuration: {sanitized}",
            )

        is_network_error = (
            isinstance(exc, (TimeoutError, ConnectionError, OSError))
            or any(
                marker in lowered
                for marker in (
                    "getaddrinfo",
                    "name or service not known",
                    "nodename nor servname",
                    "connection refused",
                    "connection reset",
                    "network",
                    "dns",
                    "timed out",
                    "timeout",
                )
            )
        )
        if is_network_error:
            logger.warning("Gemini network/DNS/timeout error: %s", sanitized)
            return (
                True,
                "PLANNER_NETWORK_ERROR",
                f"Gemini network or timeout error: {sanitized}",
            )

        if (isinstance(status_code, int) and status_code >= 500) or any(
            marker in lowered
            for marker in ("500", "502", "503", "504", "unavailable", "internal error", "backend failure")
        ):
            logger.warning("Gemini service error: %s", sanitized)
            return (
                True,
                "PLANNER_SERVICE_ERROR",
                f"Temporary Gemini service failure: {sanitized}",
            )

        logger.warning("Transient Gemini planner error: %s", sanitized)
        return (True, "PLANNER_TRANSIENT_ERROR", f"Temporary Gemini request failure: {sanitized}")

    @staticmethod
    def _build_gemini_tools(tools: list[ToolMetadata]) -> list[types.Tool]:
        if not tools:
            return []
        declarations = [
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.parameters_schema,
            )
            for tool in tools
        ]
        return [types.Tool(function_declarations=declarations)]

    @staticmethod
    def _extract_text_parts(candidate_content: Any) -> str:
        parts = getattr(candidate_content, "parts", None) or []
        texts: list[str] = []
        for part in parts:
            # Never expose private model thought parts.
            if getattr(part, "thought", False):
                continue
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and part_text.strip():
                texts.append(part_text.strip())
        return "\n".join(texts)

    @staticmethod
    def _to_gemini_contents(history: list[ConversationMessage]) -> list[types.Content]:
        contents: list[types.Content] = []
        for msg in history:
            if msg.role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg.text or "")],
                    )
                )
            elif msg.role == "model":
                if msg.raw_model_content is not None:
                    contents.append(msg.raw_model_content)
                elif msg.raw_model_content_payload is not None:
                    try:
                        contents.append(types.Content.model_validate(msg.raw_model_content_payload))
                        continue
                    except Exception:
                        pass
                else:
                    parts: list[types.Part] = []
                    if msg.text:
                        parts.append(types.Part.from_text(text=msg.text))
                    for call in msg.tool_calls:
                        parts.append(
                            types.Part.from_function_call(
                                name=call.name,
                                args=call.arguments,
                            )
                        )
                    contents.append(types.Content(role="model", parts=parts))
            elif msg.role == "tool":
                parts = []
                for obs in msg.tool_results:
                    payload = (
                        {"ok": True, "output": obs.output or {}}
                        if obs.success
                        else {
                            "ok": False,
                            "error_code": obs.error_code or "TOOL_ERROR",
                            "error": obs.error_message or "Tool execution failed.",
                        }
                    )
                    parts.append(
                        types.Part.from_function_response(
                            name=obs.tool_name,
                            response=payload,
                        )
                    )
                contents.append(types.Content(role="user", parts=parts))
        return contents

    def _generate_plan_with_prompt(self, *, prompt: str, system_instruction: str) -> ExecutionPlan:
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=ExecutionPlan,
                    temperature=0.1,
                ),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, ExecutionPlan):
                return parsed
            if isinstance(parsed, dict):
                return ExecutionPlan.model_validate(parsed)

            candidates = getattr(response, "candidates", None) or []
            raw_text = (
                self._extract_text_parts(candidates[0].content)
                if candidates and getattr(candidates[0], "content", None) is not None
                else ""
            )
            if not raw_text:
                raise PlannerError(
                    "Gemini returned an empty planning response.",
                    error_code="PLANNER_INVALID_RESPONSE",
                )
            return ExecutionPlan.model_validate_json(raw_text)
        except PlannerError:
            raise
        except ValidationError as exc:
            raise PlannerError(
                "Gemini returned an invalid execution plan structure.",
                error_code="PLANNER_INVALID_RESPONSE",
                details=exc.errors(),
            ) from exc
        except Exception as exc:
            retryable, error_code, safe_msg = self._classify_exception(exc)
            raise PlannerError(
                safe_msg,
                retryable=retryable,
                error_code=error_code,
            ) from exc

    def create_plan(
        self,
        *,
        objective: str,
        tools: list[ToolMetadata],
        workspace_context: str | None = None,
    ) -> ExecutionPlan:
        """Generate a structured ExecutionPlan using Gemini JSON schema output."""
        tool_list = ", ".join(f"{t.name} ({t.risk_level.value})" for t in tools) or "none"
        context_section = (
            f"\nInitial workspace snapshot:\n{workspace_context}\n"
            if workspace_context
            else ""
        )
        prompt = (
            f"Objective:\n{objective}\n"
            f"{context_section}\n"
            f"Available tools: {tool_list}\n"
            "Return a concise summary, ordered dependent steps, any missing_information "
            "to check first, and expected_outcomes on disk."
        )
        return self._generate_plan_with_prompt(
            prompt=prompt,
            system_instruction=self._PLANNING_SYSTEM_PROMPT,
        )

    def replan(
        self,
        *,
        objective: str,
        previous_plan: ExecutionPlan,
        failure_reason: str,
        context_summary: str,
        tools: list[ToolMetadata],
    ) -> ExecutionPlan:
        """Call Gemini to produce a revised ExecutionPlan after a failure."""
        tool_list = ", ".join(f"{t.name} ({t.risk_level.value})" for t in tools) or "none"
        prompt = (
            f"Objective:\n{objective}\n\n"
            f"Previous plan (revision {previous_plan.revision}): {previous_plan.summary}\n"
            f"Previous steps: {previous_plan.steps}\n\n"
            f"Failure reason: {failure_reason}\n\n"
            f"Observed workspace context:\n{context_summary}\n\n"
            f"Available tools: {tool_list}\n"
            "Return an updated ExecutionPlan with revised steps that recover safely."
        )
        plan = self._generate_plan_with_prompt(
            prompt=prompt,
            system_instruction=self._REPLAN_SYSTEM_PROMPT,
        )
        plan.revision = max(plan.revision, previous_plan.revision + 1)
        if not plan.replan_reason:
            plan.replan_reason = failure_reason
        return plan

    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        """Request the next reasoning step or tool call from Gemini."""
        gemini_tools = self._build_gemini_tools(tools)
        contents = self._to_gemini_contents(history)

        config_kwargs: dict[str, Any] = {
            "system_instruction": self._EXECUTION_SYSTEM_PROMPT,
            "temperature": 0.1,
        }
        if gemini_tools:
            config_kwargs["tools"] = gemini_tools

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            candidates = getattr(response, "candidates", None) or []
            candidate_content = (
                candidates[0].content
                if candidates and getattr(candidates[0], "content", None) is not None
                else None
            )
            text_output = (
                self._extract_text_parts(candidate_content)
                if candidate_content is not None
                else ""
            )

            raw_calls = getattr(response, "function_calls", None) or []
            planned_calls: list[PlannedToolCall] = []
            for call in raw_calls:
                call_name = getattr(call, "name", None)
                if not isinstance(call_name, str) or not call_name.strip():
                    raise PlannerError(
                        "Gemini returned a tool call without a valid tool name.",
                        error_code="PLANNER_INVALID_RESPONSE",
                    )
                raw_args = getattr(call, "args", None)
                if raw_args is None:
                    args_dict: dict[str, Any] = {}
                elif isinstance(raw_args, Mapping):
                    args_dict = dict(raw_args)
                else:
                    raise PlannerError(
                        f"Gemini returned malformed arguments for tool '{call_name}'.",
                        error_code="PLANNER_INVALID_RESPONSE",
                    )
                planned_calls.append(
                    PlannedToolCall(
                        name=call_name.strip(),
                        arguments=args_dict,
                        rationale=text_output or None,
                    )
                )

            if planned_calls:
                return PlannerTurn(
                    thought=text_output or None,
                    reasoning_summary=text_output or None,
                    tool_calls=planned_calls,
                    is_complete=False,
                    raw_model_content=candidate_content,
                )

            if not text_output:
                raise PlannerError(
                    "Gemini returned an empty response without tool calls or completion text.",
                    error_code="PLANNER_INVALID_RESPONSE",
                )

            return PlannerTurn(
                thought=text_output,
                reasoning_summary=text_output,
                final_answer=text_output,
                is_complete=True,
                raw_model_content=candidate_content,
            )
        except PlannerError:
            raise
        except Exception as exc:
            retryable, error_code, safe_msg = self._classify_exception(exc)
            raise PlannerError(
                safe_msg,
                retryable=retryable,
                error_code=error_code,
            ) from exc
