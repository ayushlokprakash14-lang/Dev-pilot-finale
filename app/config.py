"""Application configuration management for DevPilot."""

from datetime import datetime, timezone
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import Any, Literal
from urllib.parse import unquote, urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.models.errors import DevPilotError
from app.security.policy import validate_workspace_directory

logger = logging.getLogger("devpilot.config")


class Settings(BaseSettings):
    """Centralized, validated configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="DEVPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="DevPilot", min_length=1, max_length=64)
    app_version: str = Field(default="0.1.0", min_length=1, max_length=32)
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Secrets loaded from environment only; SecretStr prevents accidental exposure.
    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1, max_length=128)
    gemini_timeout_seconds: float = Field(default=45.0, ge=5.0, le=240.0)
    gemini_retry_backoff_seconds: float = Field(default=0.25, ge=0.0, le=10.0)
    database_url: SecretStr | None = None
    api_auth_token: SecretStr | None = None
    rate_limit_requests_per_minute: int = Field(default=60, ge=0, le=10_000)

    # Storage & runtime mode configuration
    storage_backend: Literal["auto", "local", "postgres"] = "auto"
    execution_mode: Literal["auto", "local", "serverless"] = "auto"
    virtual_workspace_id: str = Field(default="default", min_length=1, max_length=64)

    # Security and bounded execution controls
    workspace_root: Path = Field(default_factory=Path.cwd)
    workspace_config_path: Path | None = None
    run_db_path: Path | None = None
    max_agent_steps: int = Field(default=30, ge=1, le=100)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_consecutive_planning_failures: int = Field(default=2, ge=1, le=10)
    command_timeout_seconds: int = Field(default=30, ge=1, le=300)
    require_approval_for_risky_ops: bool = True

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    @model_validator(mode="before")
    @classmethod
    def apply_cloud_env_defaults(cls, data: object) -> object:
        """Pick up Vercel-injected database URLs and avoid read-only /var/task defaults."""
        if not isinstance(data, dict):
            return data
        updated: dict[str, Any] = dict(data)
        if "database_url" not in updated and "DEVPILOT_DATABASE_URL" not in os.environ:
            cloud_db = (
                os.environ.get("POSTGRES_URL")
                or os.environ.get("DATABASE_URL")
                or os.environ.get("POSTGRES_URL_NON_POOLING")
                or os.environ.get("DATABASE_URL_UNPOOLED")
            )
            if isinstance(cloud_db, str) and cloud_db.strip():
                updated["database_url"] = cloud_db.strip()

        is_vercel = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
        if (
            is_vercel
            and "workspace_root" not in updated
            and "DEVPILOT_WORKSPACE_ROOT" not in os.environ
        ):
            tmp_base = Path(tempfile.gettempdir()) / "devpilot_runtime"
            updated["workspace_root"] = tmp_base / "workspace"
            updated.setdefault("run_db_path", tmp_base / "runs.db")
            updated.setdefault("workspace_config_path", tmp_base / "workspace.json")
        return updated

    @field_validator("workspace_root", mode="after")
    @classmethod
    def resolve_workspace_root(cls, value: Path) -> Path:
        """Resolve workspace_root to a canonical absolute path."""
        return value.expanduser().resolve()

    @field_validator("gemini_api_key", "database_url", "api_auth_token", mode="before")
    @classmethod
    def empty_secret_to_none(cls, value: object) -> object:
        """Treat blank environment strings as unset secrets."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def is_vercel(self) -> bool:
        """Return whether the process is executing in Vercel serverless infrastructure."""
        return bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))

    @property
    def is_gemini_configured(self) -> bool:
        """Return whether a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    @property
    def is_database_configured(self) -> bool:
        """Return whether an external PostgreSQL connection URI is configured."""
        return bool(self.database_url and self.database_url.get_secret_value().strip())

    @property
    def is_auth_enabled(self) -> bool:
        """Return whether optional API token protection is enabled."""
        return bool(self.api_auth_token and self.api_auth_token.get_secret_value().strip())

    @property
    def resolved_storage_backend(self) -> Literal["local", "postgres"]:
        """Resolve whether workspace and run storage use Postgres or local filesystem."""
        if self.storage_backend == "postgres":
            return "postgres"
        if self.storage_backend == "local":
            return "local"
        return "postgres" if self.is_database_configured else "local"

    @property
    def resolved_execution_mode(self) -> Literal["local", "serverless"]:
        """Resolve whether agent execution uses background threads or stateless /step calls."""
        if self.execution_mode == "serverless":
            return "serverless"
        if self.execution_mode == "local":
            return "local"
        if self.is_vercel or self.resolved_storage_backend == "postgres":
            return "serverless"
        return "local"

    @property
    def effective_cors_origins(self) -> list[str]:
        """Return configured CORS origins augmented with active Vercel deployment URLs."""
        origins = list(self.cors_origins)
        for env_name in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
            host = (os.environ.get(env_name) or "").strip()
            if host:
                origin = host if host.startswith("http") else f"https://{host}"
                if origin not in origins:
                    origins.append(origin)
        return origins

    @property
    def secret_values(self) -> tuple[str, ...]:
        """Collect all configured secret strings and DB password fragments for redaction."""
        secrets: list[str] = []
        for secret in (self.gemini_api_key, self.database_url, self.api_auth_token):
            if secret is not None:
                raw = secret.get_secret_value().strip()
                if raw:
                    secrets.append(raw)
        if self.database_url is not None:
            raw_db = self.database_url.get_secret_value().strip()
            if raw_db:
                try:
                    parsed = urlparse(raw_db)
                    if parsed.password:
                        for pwd in (parsed.password, unquote(parsed.password)):
                            if pwd and len(pwd) >= 4 and pwd not in secrets:
                                secrets.append(pwd)
                except ValueError:
                    pass
        return tuple(secrets)

    @property
    def resolved_run_db_path(self) -> Path:
        """Return the resolved SQLite run storage path (isolated per workspace by default)."""
        if self.run_db_path is not None:
            return self.run_db_path.expanduser().resolve()
        return self.workspace_root / ".devpilot" / "runs.db"

    @property
    def resolved_workspace_config_path(self) -> Path:
        """Return the resolved path where selected workspace overrides are persisted."""
        if self.workspace_config_path is not None:
            return self.workspace_config_path.expanduser().resolve()
        return self.workspace_root / ".devpilot" / "workspace.json"


class WorkspaceConfigStore:
    """Thread-safe JSON persistence for the user-selected active workspace directory."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path.expanduser().resolve()
        self._lock = threading.Lock()

    def load(self) -> Path | None:
        """Load and validate the persisted workspace directory, returning None if absent/invalid."""
        with self._lock:
            if not self.config_path.exists():
                return None
            try:
                raw_text = self.config_path.read_text(encoding="utf-8")
                payload = json.loads(raw_text)
            except (OSError, json.JSONDecodeError):
                logger.warning("Ignoring unreadable persisted workspace configuration.")
                return None

            if not isinstance(payload, dict):
                return None
            raw_root = payload.get("workspace_root")
            if not isinstance(raw_root, str) or not raw_root.strip():
                return None
            try:
                return validate_workspace_directory(raw_root)
            except DevPilotError:
                logger.warning("Persisted workspace directory is no longer valid; using default.")
                return None

    def save(self, workspace_root: str | Path) -> Path:
        """Validate and atomically persist the selected active workspace directory."""
        resolved = validate_workspace_directory(workspace_root)
        payload = {
            "workspace_root": str(resolved),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        serialized = json.dumps(payload, indent=2)
        with self._lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.config_path.with_name(f"{self.config_path.name}.tmp")
            tmp_path.write_text(serialized, encoding="utf-8")
            os.replace(tmp_path, self.config_path)
        return resolved


def resolve_build_identifier() -> str:
    """Return a short, non-secret build/commit label for the running deployment."""
    for env_name, limit in (("VERCEL_GIT_COMMIT_SHA", 12), ("VERCEL_GIT_COMMIT_REF", 64)):
        value = (os.environ.get(env_name) or "").strip()
        if value:
            return value[:limit]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        value = result.stdout.strip() if result.returncode == 0 else ""
        if value:
            return value[:64]
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
