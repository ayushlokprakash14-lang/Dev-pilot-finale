"""Outbound-only HTTPS client used by the local agent."""

from __future__ import annotations

import json
from typing import Any
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

DEVICE_TOKEN_HEADER = "X-DevPilot-Device-Token"
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class AgentTransportError(RuntimeError):
    """Raised when the DevPilot server cannot be reached or rejects a call."""


def validate_server_url(server_url: str) -> str:
    """Require HTTPS, except for a local development server."""
    cleaned = server_url.strip().rstrip("/")
    parsed = urlparse.urlparse(cleaned)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise AgentTransportError("Server URL must be a full HTTPS URL.")
    if parsed.scheme == "http" and parsed.hostname not in _LOCAL_HOSTS:
        raise AgentTransportError("Server URL must use HTTPS.")
    return cleaned


class AgentClient:
    """Minimal HTTPS client: pair and heartbeat only."""

    def __init__(self, server_url: str, *, timeout: float = 15.0) -> None:
        self.server_url = validate_server_url(server_url)
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        all_headers = {"Content-Type": "application/json", **headers}
        request = urlrequest.Request(
            f"{self.server_url}{path}", data=body, headers=all_headers, method="POST"
        )
        try:
            with urlrequest.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urlerror.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except OSError:
                detail = ""
            raise AgentTransportError(
                f"Server returned HTTP {exc.code} for {path}. {detail}".strip()
            ) from exc
        except (urlerror.URLError, TimeoutError, OSError) as exc:
            raise AgentTransportError(f"Cannot reach {self.server_url}: {exc}") from exc
        try:
            return json.loads(raw or "{}")
        except json.JSONDecodeError as exc:
            raise AgentTransportError("Server reply was not valid JSON.") from exc

    def pair(self, *, code: str, device_name: str, platform: str) -> dict[str, Any]:
        """Exchange a pairing code for a device token."""
        return self._post(
            "/api/v1/local-agent/pair",
            {"code": code, "device_name": device_name, "platform": platform},
            headers={},
        )

    def heartbeat(self, device_token: str) -> dict[str, Any]:
        """Send a heartbeat and receive pending commands."""
        return self._post(
            "/api/v1/local-agent/heartbeat",
            {},
            headers={DEVICE_TOKEN_HEADER: device_token},
        )
