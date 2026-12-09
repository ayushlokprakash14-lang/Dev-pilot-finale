"""Domain exception hierarchy for structured error handling."""

from typing import Any


class DevPilotError(Exception):
    """Base exception for all controlled DevPilot errors."""

    status_code: int = 500
    error_code: str = "DEVPILOT_ERROR"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | list[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.details = details


class ConfigurationError(DevPilotError):
    """Raised when required configuration is invalid or missing."""

    status_code = 500
    error_code = "CONFIGURATION_ERROR"


class SecurityViolationError(DevPilotError):
    """Raised when an operation violates security policy."""

    status_code = 403
    error_code = "SECURITY_VIOLATION"


class WorkspaceBoundaryError(SecurityViolationError):
    """Raised when a path escapes the configured workspace root."""

    status_code = 403
    error_code = "WORKSPACE_BOUNDARY_VIOLATION"


class ApprovalRequiredError(SecurityViolationError):
    """Raised when a risky operation requires explicit user approval."""

    status_code = 409
    error_code = "APPROVAL_REQUIRED"


class ToolValidationError(DevPilotError):
    """Raised when tool arguments fail schema validation."""

    status_code = 400
    error_code = "TOOL_VALIDATION_ERROR"


class ToolNotFoundError(DevPilotError):
    """Raised when a requested tool does not exist in the registry."""

    status_code = 404
    error_code = "TOOL_NOT_FOUND"


class ToolExecutionError(DevPilotError):
    """Raised when a validated tool fails during execution."""

    status_code = 500
    error_code = "TOOL_EXECUTION_ERROR"


class PlannerError(DevPilotError):
    """Raised when the AI reasoning/planning backend fails."""

    status_code = 502
    error_code = "PLANNER_ERROR"

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        error_code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | list[Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            status_code=status_code,
            details=details,
        )
        self.retryable = retryable
