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


def summarize_content_signatures(content: Any) -> tuple[int, int]:
    """Return (function_call_parts, signed_function_call_parts) for a Content object or dict."""
    if content is None:
        return 0, 0
    if isinstance(content, Mapping):
        parts = content.get("parts") or []
    else:
        parts = getattr(content, "parts", None) or []
    total_fc = 0
    signed_fc = 0
    for part in parts:
        if isinstance(part, Mapping):
            fc = part.get("function_call") or part.get("functionCall")
            sig = part.get("thought_signature") or part.get("thoughtSignature")
        else:
            fc = getattr(part, "function_call", None)
            sig = getattr(part, "thought_signature", None)
        if fc is not None:
            total_fc += 1
            if sig:
                signed_fc += 1
    return total_fc, signed_fc


def count_content_parts(content: Any) -> int:
    """Return number of parts on a Content object or dict."""
    if content is None:
        return 0
    if isinstance(content, Mapping):
        parts = content.get("parts") or []
    else:
        parts = getattr(content, "parts", None) or []
    return len(parts)


def sdk_supports_thought_signatures() -> bool:
    """Verify the installed google-genai SDK exposes Part.thought_signature."""
    part_cls = getattr(types, "Part", None)
    fields = getattr(part_cls, "model_fields", None)
    return isinstance(fields, Mapping) and "thought_signature" in fields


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
    call_id: str | None = None


class ToolObservation(BaseModel):
    """Result of executing a single tool call, returned to the planner."""

    tool_name: str
    call_id: str | None = None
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

    @staticmethod
    def _dump_raw_content(raw_content: Any) -> dict[str, Any] | None:
        if raw_content is None:
            return None
        for serializer_name, kwargs in (
            ("model_dump", {"mode": "json", "exclude_none": True}),
            ("to_json_dict", {}),
        ):
            serializer = getattr(raw_content, serializer_name, None)
            if callable(serializer):
                try:
                    dumped = serializer(**kwargs)
                    if isinstance(dumped, dict):
                        return dumped
                except Exception as exc:
                    logger.warning(
                        "Failed to serialize Gemini Content via %s (%s)",
                        serializer_name,
                        type(exc).__name__,
                    )
        if isinstance(raw_content, Mapping):
            return dict(raw_content)
        fc_count, _ = summarize_content_signatures(raw_content)
        if fc_count > 0:
            logger.error(
                "Gemini Content with %d functionCall part(s) could not be serialized to raw_model_content_payload",
                fc_count,
            )
        return None

    def model_post_init(self, __context: Any) -> None:
        if self.raw_model_content is not None and self.raw_model_content_payload is None:
            self.raw_model_content_payload = self._dump_raw_content(self.raw_model_content)


class PlannerTurn(BaseModel):
    """Single reasoning step returned by a planner."""

    thought: str | None = None
    reasoning_summary: str | None = None
    tool_calls: list[PlannedToolCall] = Field(default_factory=list)
    final_answer: str | None = None
    is_complete: bool = False
    revised_plan: ExecutionPlan | None = None
    raw_model_content: Any = Field(default=None, exclude=True)
    raw_model_content_payload: dict[str, Any] | None = None

    def model_post_init(self, __context: Any) -> None:
        if self.raw_model_content is not None and self.raw_model_content_payload is None:
            self.raw_model_content_payload = ConversationMessage._dump_raw_content(
                self.raw_model_content
            )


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
            if not sdk_supports_thought_signatures():
                raise ConfigurationError(
                    "Installed google-genai SDK does not expose Part.thought_signature; "
                    "upgrade to google-genai>=1.75.0."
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
    def _count_content_signatures(content: Any) -> tuple[int, int]:
        """Return (total_function_call_parts, signed_function_call_parts) without reading values."""
        return summarize_content_signatures(content)

    @classmethod
    def _inspect_and_log_outbound_contents(
        cls, contents: list[types.Content], sources: list[str]
    ) -> None:
        """Emit non-sensitive diagnostic logs verifying functionCall thought_signature and pairing integrity."""
        total_parts = 0
        total_fc = 0
        signed_fc = 0
        total_fr = 0
        paired_fr = 0
        unpaired_fr = 0
        missing_positions: list[str] = []
        pending_fc_names: list[str] = []
        for idx, content in enumerate(contents):
            role = getattr(content, "role", None)
            parts = getattr(content, "parts", None) or []
            total_parts += len(parts)
            if role == "model":
                pending_fc_names = []
                for part_idx, part in enumerate(parts):
                    fc = getattr(part, "function_call", None)
                    if fc is not None:
                        total_fc += 1
                        fc_name = getattr(fc, "name", None) or "unknown"
                        pending_fc_names.append(fc_name)
                        if getattr(part, "thought_signature", None):
                            signed_fc += 1
                        else:
                            missing_positions.append(f"pos={idx + 1}:part={part_idx}:{fc_name}")
            elif role == "user":
                fr_parts = [
                    getattr(part, "function_response", None)
                    for part in parts
                    if getattr(part, "function_response", None) is not None
                ]
                if fr_parts:
                    remaining_expected = list(pending_fc_names)
                    for fr in fr_parts:
                        total_fr += 1
                        fr_name = getattr(fr, "name", None)
                        if fr_name and fr_name in remaining_expected:
                            remaining_expected.remove(fr_name)
                            paired_fr += 1
                        else:
                            unpaired_fr += 1
                    pending_fc_names = remaining_expected

        logger.info(
            "Stage E outbound Gemini request: contents=%d parts=%d model_fc_parts=%d "
            "signed_fc_parts=%d fr_parts=%d paired_fr_parts=%d unpaired_fr_parts=%d model_sources=%s",
            len(contents),
            total_parts,
            total_fc,
            signed_fc,
            total_fr,
            paired_fr,
            unpaired_fr,
            ",".join(sources) if sources else "none",
        )
        if missing_positions:
            logger.warning(
                "Gemini outbound history contains unsigned functionCall parts (%s)",
                ", ".join(missing_positions),
            )
        if unpaired_fr:
            logger.warning(
                "Gemini outbound history contains %d unpaired functionResponse part(s)",
                unpaired_fr,
            )

    @staticmethod
    def _to_gemini_contents(history: list[ConversationMessage]) -> list[types.Content]:
        contents, _ = GeminiPlanner._to_gemini_contents_with_sources(history)
        return contents

    @staticmethod
    def _to_gemini_contents_with_sources(
        history: list[ConversationMessage],
    ) -> tuple[list[types.Content], list[str]]:
        contents: list[types.Content] = []
        model_sources: list[str] = []
        for idx, msg in enumerate(history):
            if msg.role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg.text or "")],
                    )
                )
            elif msg.role == "model":
                if msg.raw_model_content is not None:
                    if isinstance(msg.raw_model_content, types.Content):
                        contents.append(msg.raw_model_content)
                    else:
                        try:
                            contents.append(types.Content.model_validate(msg.raw_model_content))
                        except Exception as exc:
                            logger.error(
                                "Failed to validate in-memory raw_model_content at turn=%d (%s)",
                                idx,
                                type(exc).__name__,
                            )
                            raise PlannerError(
                                "In-memory Gemini model response payload is invalid.",
                                retryable=False,
                                error_code="PLANNER_HISTORY_CORRUPTED",
                            ) from exc
                    model_sources.append("raw")
                elif msg.raw_model_content_payload is not None:
                    try:
                        contents.append(types.Content.model_validate(msg.raw_model_content_payload))
                    except Exception as exc:
                        logger.error(
                            "Failed to reconstruct persisted Gemini model turn at turn=%d (%s)",
                            idx,
                            type(exc).__name__,
                        )
                        raise PlannerError(
                            "Persisted Gemini model response payload is corrupted and cannot preserve thought signatures.",
                            retryable=False,
                            error_code="PLANNER_HISTORY_CORRUPTED",
                        ) from exc
                    model_sources.append("payload")
                else:
                    if msg.tool_calls:
                        logger.warning(
                            "Reconstructing model turn=%d from simplified fallback without raw_model_content "
                            "(tool_calls=%s lack thought_signature)",
                            idx,
                            [c.name for c in msg.tool_calls],
                        )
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
                    model_sources.append("fallback")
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
                    if obs.call_id:
                        parts.append(
                            types.Part(
                                function_response=types.FunctionResponse(
                                    name=obs.tool_name,
                                    response=payload,
                                    id=obs.call_id,
                                )
                            )
                        )
                    else:
                        parts.append(
                            types.Part.from_function_response(
                                name=obs.tool_name,
                                response=payload,
                            )
                        )
                contents.append(types.Content(role="user", parts=parts))
        return contents, model_sources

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
        contents, model_sources = self._to_gemini_contents_with_sources(history)
        self._inspect_and_log_outbound_contents(contents, model_sources)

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
            if candidate_content is not None:
                resp_fc, resp_signed = self._count_content_signatures(candidate_content)
                resp_parts = count_content_parts(candidate_content)
                logger.info(
                    "Stage A SDK response received: contents=1 parts=%d function_call_parts=%d "
                    "signed_fc_parts=%d raw_content_present=True",
                    resp_parts,
                    resp_fc,
                    resp_signed,
                )
            else:
                logger.info(
                    "Stage A SDK response received: contents=0 parts=0 function_call_parts=0 "
                    "signed_fc_parts=0 raw_content_present=False"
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
                raw_call_id = getattr(call, "id", None)
                call_id = raw_call_id.strip() if isinstance(raw_call_id, str) and raw_call_id.strip() else None
                planned_calls.append(
                    PlannedToolCall(
                        name=call_name.strip(),
                        arguments=args_dict,
                        rationale=text_output or None,
                        call_id=call_id,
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
