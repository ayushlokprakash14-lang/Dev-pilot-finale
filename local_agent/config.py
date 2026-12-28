"""Local configuration, log, and emergency-stop paths for the DeskPilot agent."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

DEFAULT_SERVER_URL = "https://devpilot.app"
CONFIG_FILE_NAME = "config.json"
LOG_FILE_NAME = "agent.log"
STOP_FILE_NAME = "STOP"


def agent_home() -> Path:
    """Return the agent home folder (override with DESKPILOT_AGENT_HOME)."""
    override = os.environ.get("DESKPILOT_AGENT_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".deskpilot-agent").resolve()


def config_path() -> Path:
    """Path of the paired-device configuration file."""
    return agent_home() / CONFIG_FILE_NAME


def log_path() -> Path:
    """Path of the local command log file."""
    return agent_home() / LOG_FILE_NAME


def stop_flag_path() -> Path:
    """Path of the emergency-stop flag file."""
    return agent_home() / STOP_FILE_NAME


def utc_now() -> datetime:
    """Return the current time in UTC."""
    return datetime.now(timezone.utc)


@dataclass
class AgentConfig:
    """Persisted pairing state for one device."""

    device_id: str
    device_token: str
    server_url: str
    allowed_folder: str
    device_name: str
    platform: str
    paired_at: str = ""
    last_heartbeat: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "device_token": self.device_token,
            "server_url": self.server_url,
            "allowed_folder": self.allowed_folder,
            "device_name": self.device_name,
            "platform": self.platform,
            "paired_at": self.paired_at,
            "last_heartbeat": self.last_heartbeat,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AgentConfig":
        required = ("device_id", "device_token", "server_url", "allowed_folder")
        missing = [key for key in required if not str(payload.get(key, "")).strip()]
        if missing:
            raise ValueError(f"Agent configuration is missing: {', '.join(missing)}")
        return cls(
            device_id=str(payload["device_id"]),
            device_token=str(payload["device_token"]),
            server_url=str(payload["server_url"]),
            allowed_folder=str(payload["allowed_folder"]),
            device_name=str(payload.get("device_name") or "device"),
            platform=str(payload.get("platform") or "unknown"),
            paired_at=str(payload.get("paired_at") or ""),
            last_heartbeat=payload.get("last_heartbeat"),
        )

    def save(self, path: Path | None = None) -> Path:
        """Write the configuration with owner-only permissions."""
        target = path or config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "AgentConfig":
        target = path or config_path()
        if not target.exists():
            raise FileNotFoundError(
                "Device is not paired yet. Run: deskpilot-agent pair <code> --folder <path>"
            )
        return cls.from_dict(json.loads(target.read_text(encoding="utf-8")))

    def record_heartbeat(self, when: datetime | None = None) -> None:
        """Remember the last successful heartbeat time for `status`."""
        self.last_heartbeat = (when or utc_now()).astimezone(timezone.utc).isoformat()
