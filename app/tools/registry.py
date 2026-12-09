"""Controlled tool registry and safe, validated tool execution."""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError

from app.models.errors import (
    ApprovalRequiredError,
    ConfigurationError,
    DevPilotError,
    SecurityViolationError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
)
from app.security.policy import OperationDecision, RiskLevel, SecurityPolicy


class ToolMetadata(BaseModel):
    """Serializable tool descriptor exposed to the orchestrator and planner."""

    name: str
    description: str
    risk_level: RiskLevel
    parameters_schema: dict[str, Any]


class BaseTool(ABC):
    """Base contract for all DevPilot tools."""

    name: str
    description: str
    risk_level: RiskLevel = RiskLevel.LOW
    input_schema: type[BaseModel]

    def validate_args(self, raw_args: dict[str, Any]) -> BaseModel:
        """Validate raw tool arguments against the tool's Pydantic schema."""
        if not isinstance(raw_args, dict):
            raise ToolValidationError(
                f"Arguments for tool '{self.name}' must be a JSON object.",
            )
        try:
            return self.input_schema.model_validate(raw_args)
        except ValidationError as exc:
            raise ToolValidationError(
                f"Invalid arguments for tool '{self.name}'.",
                details=exc.errors(),
            ) from exc

    def metadata(self) -> ToolMetadata:
        """Return safe metadata describing this tool."""
        return ToolMetadata(
            name=self.name,
            description=self.description,
            risk_level=self.risk_level,
            parameters_schema=self.input_schema.model_json_schema(),
        )

    @abstractmethod
    def execute(self, args: BaseModel) -> dict[str, Any]:
        """Execute the tool with pre-validated arguments."""


class ToolRegistry:
    """Explicit registry controlling which tools exist and how they are executed."""

    def __init__(self, security_policy: SecurityPolicy | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._security_policy = security_policy

    def register(self, tool: BaseTool) -> None:
        """Register a tool under its unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        """Look up a registered tool by name."""
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered.")
        return self._tools[name]

    def list_metadata(self) -> list[ToolMetadata]:
        """Return metadata for all registered tools."""
        return [tool.metadata() for tool in self._tools.values()]

    def execute(
        self,
        name: str,
        raw_args: dict[str, Any],
        *,
        security_policy: SecurityPolicy | None = None,
        approved: bool = False,
    ) -> dict[str, Any]:
        """Validate policy, arguments, and execute a registered tool safely."""
        policy = security_policy or self._security_policy
        if policy is None:
            raise ConfigurationError(
                "SecurityPolicy is required before executing any tool."
            )

        try:
            tool = self.get(name)
        except KeyError as exc:
            raise ToolNotFoundError(
                f"Tool '{name}' is not registered.",
                details={"tool_name": name},
            ) from exc

        decision = policy.evaluate_risk(tool.risk_level)
        if decision == OperationDecision.DENY:
            raise SecurityViolationError(
                f"Tool '{tool.name}' is denied by security policy.",
                details={"tool_name": tool.name, "risk_level": tool.risk_level.value},
            )
        if decision == OperationDecision.REQUIRE_APPROVAL and not approved:
            raise ApprovalRequiredError(
                f"Tool '{tool.name}' requires explicit approval before execution.",
                details={"tool_name": tool.name, "risk_level": tool.risk_level.value},
            )

        validated_args = tool.validate_args(raw_args)

        try:
            execute_with_policy = getattr(tool, "execute_with_policy", None)
            if callable(execute_with_policy):
                return execute_with_policy(validated_args, policy)
            return tool.execute(validated_args)
        except DevPilotError:
            raise
        except Exception as exc:
            raise ToolExecutionError(
                f"Unexpected failure while executing tool '{tool.name}'.",
                details={"tool_name": tool.name, "error_type": type(exc).__name__},
            ) from exc
