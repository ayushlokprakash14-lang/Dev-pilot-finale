"""Request and response schemas for local agent pairing and heartbeats."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PairingCodeResponse(BaseModel):
    """Short-lived, single-use code the user types on the laptop."""

    code: str = Field(min_length=6, max_length=6)
    expires_at: datetime


class PairDeviceRequest(BaseModel):
    """Pairing payload sent by the local agent over an outbound HTTPS call."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=6, max_length=6)
    device_name: str = Field(min_length=1, max_length=64)
    platform: str = Field(default="unknown", min_length=1, max_length=32)

    @field_validator("code")
    @classmethod
    def require_digits(cls, value: str) -> str:
        """Reject non-numeric pairing codes before any storage lookup."""
        cleaned = value.strip()
        if not cleaned.isdigit():
            raise ValueError("Pairing code must contain 6 digits.")
        return cleaned


class PairDeviceResponse(BaseModel):
    """Device identity and the one-time plain token returned on pairing."""

    device_id: str
    device_token: str


class LocalCommand(BaseModel):
    """One harmless command queued for a paired device."""

    id: str
    tool: Literal["list_files"] = "list_files"
    arguments: dict[str, Any] = Field(default_factory=dict)


class HeartbeatResponse(BaseModel):
    """Heartbeat reply carrying the device state and any pending commands."""

    device_id: str
    server_time: datetime
    commands: list[LocalCommand] = Field(default_factory=list)


class DeviceInfo(BaseModel):
    """Dashboard view of one paired device."""

    id: str
    name: str
    platform: str
    created_at: datetime
    last_seen: datetime | None = None
    online: bool = False
    revoked: bool = False


class DeviceListResponse(BaseModel):
    """All devices owned by the requesting user."""

    devices: list[DeviceInfo] = Field(default_factory=list)


class QueueCommandRequest(BaseModel):
    """Command the user asks a device to run on its next heartbeat."""

    model_config = ConfigDict(extra="forbid")

    tool: Literal["list_files"] = "list_files"
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Only a relative path argument is accepted for the list_files tool."""
        extra = set(value) - {"path"}
        if extra:
            raise ValueError(f"Unsupported arguments: {sorted(extra)}")
        path = value.get("path", ".")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Path must be a non-empty string.")
        return {"path": path.strip()}


class QueueCommandResponse(BaseModel):
    """Identifier of the queued command."""

    command_id: str
