"""Common API response and structured error schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Non-sensitive service health status response."""

    status: str = Field(default="ok")
    service: str
    version: str
    environment: str
    gemini_configured: bool
    database_configured: bool = False
    storage_durable: bool = True
    execution_mode: str = "local"
    timestamp: datetime


class ErrorDetail(BaseModel):
    """Machine-readable error payload."""

    code: str
    message: str
    details: dict[str, Any] | list[Any] | None = None


class ErrorResponse(BaseModel):
    """Consistent top-level API error envelope."""

    error: ErrorDetail
    request_id: str | None = None


class AgentRunRequest(BaseModel):
    """Request payload to execute an autonomous engineering objective."""

    objective: str = Field(
        min_length=1,
        max_length=4000,
        description="Natural-language engineering task to execute within the workspace.",
    )

    @field_validator("objective")
    @classmethod
    def require_non_blank_objective(cls, value: str) -> str:
        """Reject whitespace-only objectives."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Objective must not be blank.")
        return stripped


class ApprovalDecisionRequest(BaseModel):
    """User authorization decision for an awaiting-approval tool execution."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str = Field(min_length=1, max_length=128)
    decision: Literal["approve", "reject"]
    reason: str | None = Field(default=None, max_length=500)


class SystemInfoResponse(BaseModel):
    """Non-sensitive backend configuration and workspace metadata for the UI."""

    app_name: str
    app_version: str
    build_id: str | None = None
    environment: str
    gemini_configured: bool
    gemini_model: str
    workspace_root: str
    max_agent_steps: int
    max_retries: int
    max_consecutive_planning_failures: int
    require_approval_for_risky_ops: bool
    storage_backend: str = "local"
    execution_mode: str = "local"
    storage_durable: bool = True
    database_configured: bool = False
    database_connected: bool = False
    database_error: str | None = None
    auth_required: bool = False
    tools: list[dict[str, Any]] = Field(default_factory=list)


class WorkspaceUpdateRequest(BaseModel):
    """Request payload to switch the active configured workspace directory."""

    model_config = ConfigDict(extra="forbid")

    workspace_root: str = Field(
        min_length=1,
        max_length=1024,
        description="Canonical absolute path to an existing workspace directory.",
    )

    @field_validator("workspace_root")
    @classmethod
    def require_non_blank_workspace(cls, value: str) -> str:
        """Reject whitespace-only workspace paths."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Workspace path must not be blank.")
        return stripped


class WorkspaceResponse(BaseModel):
    """Active configured workspace metadata and switch readiness."""

    workspace_root: str
    persisted: bool = True
    can_switch: bool = True
    active_runs_count: int = 0
    storage_backend: str = "local"
    message: str | None = None
