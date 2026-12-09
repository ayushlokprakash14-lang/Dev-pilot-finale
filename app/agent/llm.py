"""AI planning and reasoning integration using the official Google GenAI SDK."""

from abc import ABC, abstractmethod
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.models.errors import ConfigurationError, PlannerError
from app.security.policy import redact_secrets
from app.tools.registry import ToolMetadata


class ExecutionPlan(BaseModel):
    """Structured plan created before tool execution begins."""

    summary: str = Field(min_length=1)
    steps: list[str] = Field(default_factory=list)


class PlannedToolCall(BaseModel):
    """Single tool invocation requested by the planner."""

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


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


class PlannerTurn(BaseModel):
    """Single reasoning step returned by a planner."""

    thought: str | None = None
    tool_calls: list[PlannedToolCall] = Field(default_factory=list)
    final_answer: str | None = None
    is_complete: bool = False
    raw_model_content: Any = Field(default=None, exclude=True)


class AgentPlanner(ABC):
    """Abstract reasoning interface separating AI planning from tool execution."""

    @abstractmethod
    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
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


class GeminiPlanner(AgentPlanner):
    """Gemini-backed planner implemented with the official google-genai SDK."""

    _PLANNING_SYSTEM_PROMPT = (
        "You are DevPilot, an autonomous software engineering planner. "
        "Given an objective and available workspace tools, produce a concise, "
        "practical step-by-step execution plan strictly scoped to the project workspace."
    )

    _EXECUTION_SYSTEM_PROMPT = (
        "You are DevPilot, an autonomous software engineering agent. "
        "Inspect the workspace before editing files, use only the provided tools, "
        "respect workspace boundaries, recover from tool errors by reading error messages, "
        "and provide a factual summary once the objective is complete."
    )

    def __init__(self, *, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.model = settings.gemini_model
        self._secret_tuple: tuple[str, ...] = (
            (settings.gemini_api_key.get_secret_value(),)
            if settings.is_gemini_configured and settings.gemini_api_key
            else ()
        )
        if client is not None:
            self._client = client
        else:
            if not settings.is_gemini_configured or settings.gemini_api_key is None:
                raise ConfigurationError("Gemini API key is not configured.")
            self._client = genai.Client(
                api_key=settings.gemini_api_key.get_secret_value()
            )

    def _sanitize_error(self, exc: Exception) -> str:
        return redact_secrets(str(exc), extra_secrets=self._secret_tuple)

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

    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        """Generate a structured ExecutionPlan using Gemini JSON schema output."""
        tool_list = ", ".join(f"{t.name} ({t.risk_level.value})" for t in tools) or "none"
        prompt = (
            f"Objective:\n{objective}\n\n"
            f"Available tools: {tool_list}\n"
            "Return a concise summary and ordered list of concrete steps."
        )
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=self._PLANNING_SYSTEM_PROMPT,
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
                raise PlannerError("Gemini returned an empty planning response.")
            return ExecutionPlan.model_validate_json(raw_text)
        except PlannerError:
            raise
        except ValidationError as exc:
            raise PlannerError(
                "Gemini returned an invalid execution plan structure.",
                details=exc.errors(),
            ) from exc
        except Exception as exc:
            raise PlannerError(
                f"Gemini planning request failed: {self._sanitize_error(exc)}"
            ) from exc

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
        except Exception as exc:
            raise PlannerError(
                f"Gemini execution turn failed: {self._sanitize_error(exc)}"
            ) from exc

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
        planned_calls = [
            PlannedToolCall(
                name=call.name,
                arguments=dict(call.args or {}),
            )
            for call in raw_calls
            if getattr(call, "name", None)
        ]

        if planned_calls:
            return PlannerTurn(
                thought=text_output or None,
                tool_calls=planned_calls,
                is_complete=False,
                raw_model_content=candidate_content,
            )

        return PlannerTurn(
            thought=text_output or None,
            final_answer=text_output or "Objective completed.",
            is_complete=True,
            raw_model_content=candidate_content,
        )
