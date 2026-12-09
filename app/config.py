"""Application configuration management for DevPilot."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1, max_length=128)

    # Security and bounded execution controls
    workspace_root: Path = Field(default_factory=Path.cwd)
    run_db_path: Path | None = None
    max_agent_steps: int = Field(default=30, ge=1, le=100)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_consecutive_planning_failures: int = Field(default=2, ge=1, le=10)
    command_timeout_seconds: int = Field(default=30, ge=1, le=300)
    require_approval_for_risky_ops: bool = True

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    @field_validator("workspace_root", mode="after")
    @classmethod
    def resolve_workspace_root(cls, value: Path) -> Path:
        """Resolve workspace_root to a canonical absolute path."""
        return value.expanduser().resolve()

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def empty_api_key_to_none(cls, value: object) -> object:
        """Treat blank environment strings as unset API keys."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def is_gemini_configured(self) -> bool:
        """Return whether a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    @property
    def resolved_run_db_path(self) -> Path:
        """Return the resolved SQLite run storage path (isolated per workspace by default)."""
        if self.run_db_path is not None:
            return self.run_db_path.expanduser().resolve()
        return self.workspace_root / ".devpilot" / "runs.db"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
