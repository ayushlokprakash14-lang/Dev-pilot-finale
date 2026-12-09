"""Common API response and structured error schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Non-sensitive service health status response."""

    status: str = Field(default="ok")
    service: str
    version: str
    environment: str
    gemini_configured: bool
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
