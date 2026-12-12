"""HTTP routes for local agent pairing, heartbeat, device listing, and revoke."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import secrets
from typing import Any, Callable
from uuid import uuid4

from fastapi import APIRouter, Request, status

from app.local_agent.models import (
    DeviceInfo,
    DeviceListResponse,
    HeartbeatResponse,
    LocalCommand,
    PairDeviceRequest,
    PairDeviceResponse,
    PairingCodeResponse,
    QueueCommandRequest,
    QueueCommandResponse,
)
from app.models.errors import DevPilotError

DEVICE_TOKEN_HEADER = "X-DevPilot-Device-Token"
PAIRING_CODE_TTL_SECONDS = 300
OFFLINE_AFTER_SECONDS = 60
LOCAL_OWNER_ID = "local-user"


def hash_secret(value: str) -> str:
    """Hash a token or pairing code so only the digest is stored."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _request_credential(request: Request) -> str:
    """Read the user's API token from either supported header."""
    provided = (request.headers.get("X-DevPilot-Token") or "").strip()
    if not provided:
        auth_header = (request.headers.get("Authorization") or "").strip()
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()
    return provided


def _owner_id(request: Request) -> str:
    """Return the signed-in user identity derived from the API token.

    DevPilot currently authenticates users with one API token, so the token's
    digest is the user identity. When auth is disabled, one local user owns all
    devices.
    """
    settings = request.app.state.settings
    credential = _request_credential(request)
    if settings.is_auth_enabled and credential:
        return hash_secret(f"owner:{credential}")
    return LOCAL_OWNER_ID


def _now(request: Request) -> datetime:
    clock = getattr(request.app.state, "local_agent_clock", None)
    value = clock() if callable(clock) else datetime.now(timezone.utc)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _device_token(request: Request) -> str:
    token = (request.headers.get(DEVICE_TOKEN_HEADER) or "").strip()
    if not token:
        raise DevPilotError(
            "Device token required.",
            error_code="UNAUTHORIZED",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    return token


def _authorized_device(request: Request) -> Any:
    """Resolve the device for a heartbeat, rejecting unknown or revoked tokens."""
    store = request.app.state.local_agent_store
    token_hash = hash_secret(_device_token(request))
    device = store.find_device_by_token(token_hash)
    if device is None or device.revoked:
        raise DevPilotError(
            "Device token is not valid.",
            error_code="UNAUTHORIZED",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    return device


def _device_info(device: Any, now: datetime) -> DeviceInfo:
    online = (
        device.last_seen is not None
        and (now - device.last_seen).total_seconds() <= OFFLINE_AFTER_SECONDS
    )
    return DeviceInfo(
        id=device.device_id,
        name=device.device_name,
        platform=device.platform,
        created_at=device.created_at,
        last_seen=device.last_seen,
        online=bool(online and not device.revoked),
        revoked=device.revoked,
    )


def create_local_agent_router(
    *,
    authorize: Callable[[Request, Any], None],
    enforce_rate_limit: Callable[..., None],
) -> APIRouter:
    """Build the router, wiring the app's existing auth and rate-limit helpers."""
    router = APIRouter(prefix="/api/v1/local-agent", tags=["local-agent"])

    @router.post(
        "/pairing-codes",
        response_model=PairingCodeResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_pairing_code(request: Request) -> PairingCodeResponse:
        """Create a short-lived 6-digit code for the signed-in user."""
        settings = request.app.state.settings
        authorize(request, settings)
        enforce_rate_limit(request, settings, bucket="mutating")
        now = _now(request)
        expires_at = now + timedelta(seconds=PAIRING_CODE_TTL_SECONDS)
        code = f"{secrets.randbelow(1_000_000):06d}"
        request.app.state.local_agent_store.store_pairing_code(
            code_hash=hash_secret(f"code:{code}"),
            owner_id=_owner_id(request),
            now=now,
            expires_at=expires_at,
        )
        return PairingCodeResponse(code=code, expires_at=expires_at)

    @router.post("/pair", response_model=PairDeviceResponse)
    def pair_device(request: Request, payload: PairDeviceRequest) -> PairDeviceResponse:
        """Consume a pairing code and return a new device token exactly once."""
        store = request.app.state.local_agent_store
        now = _now(request)
        owner_id = store.consume_pairing_code(
            code_hash=hash_secret(f"code:{payload.code.strip()}"), now=now
        )
        if owner_id is None:
            raise DevPilotError(
                "Pairing code is invalid or expired.",
                error_code="INVALID_PAIRING_CODE",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        device_token = secrets.token_urlsafe(32)
        device = store.create_device(
            device_id=uuid4().hex,
            owner_id=owner_id,
            device_name=payload.device_name.strip(),
            platform=payload.platform.strip(),
            token_hash=hash_secret(device_token),
            now=now,
        )
        return PairDeviceResponse(device_id=device.device_id, device_token=device_token)

    @router.post("/heartbeat", response_model=HeartbeatResponse)
    def heartbeat(request: Request) -> HeartbeatResponse:
        """Update last_seen and return the pending commands for this device."""
        device = _authorized_device(request)
        store = request.app.state.local_agent_store
        now = _now(request)
        store.touch_device(device.device_id, now)
        commands = [
            LocalCommand(id=item["id"], tool=item["tool"], arguments=item["arguments"])
            for item in store.take_pending_commands(device.device_id, now)
        ]
        return HeartbeatResponse(device_id=device.device_id, server_time=now, commands=commands)

    @router.get("/devices", response_model=DeviceListResponse)
    def list_devices(request: Request) -> DeviceListResponse:
        """List the signed-in user's devices with online state and last seen."""
        settings = request.app.state.settings
        authorize(request, settings)
        now = _now(request)
        devices = request.app.state.local_agent_store.list_devices(_owner_id(request))
        return DeviceListResponse(devices=[_device_info(device, now) for device in devices])

    @router.post("/devices/{device_id}/revoke", response_model=DeviceInfo)
    def revoke_device(request: Request, device_id: str) -> DeviceInfo:
        """Stop a device at once. Only its owner can revoke it."""
        settings = request.app.state.settings
        authorize(request, settings)
        enforce_rate_limit(request, settings, bucket="mutating")
        store = request.app.state.local_agent_store
        now = _now(request)
        owner_id = _owner_id(request)
        device = store.get_device(owner_id, device_id)
        if device is None:
            raise DevPilotError(
                "Device not found.",
                error_code="DEVICE_NOT_FOUND",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        store.revoke_device(owner_id, device_id, now)
        refreshed = store.get_device(owner_id, device_id)
        return _device_info(refreshed or device, now)

    @router.post("/devices/{device_id}/commands", response_model=QueueCommandResponse)
    def queue_command(
        request: Request, device_id: str, payload: QueueCommandRequest
    ) -> QueueCommandResponse:
        """Queue the single harmless tool for delivery on the next heartbeat."""
        settings = request.app.state.settings
        authorize(request, settings)
        enforce_rate_limit(request, settings, bucket="mutating")
        store = request.app.state.local_agent_store
        owner_id = _owner_id(request)
        device = store.get_device(owner_id, device_id)
        if device is None:
            raise DevPilotError(
                "Device not found.",
                error_code="DEVICE_NOT_FOUND",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        if device.revoked:
            raise DevPilotError(
                "Device is revoked and cannot receive commands.",
                error_code="DEVICE_REVOKED",
                status_code=status.HTTP_409_CONFLICT,
            )
        command_id = uuid4().hex
        store.queue_command(
            command_id=command_id,
            device_id=device.device_id,
            tool=payload.tool,
            arguments=payload.arguments,
            now=_now(request),
        )
        return QueueCommandResponse(command_id=command_id)

    return router
