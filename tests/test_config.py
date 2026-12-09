"""Tests for configuration loading, validation bounds, and secret handling."""

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_defaults_and_workspace_resolution(tmp_path, monkeypatch) -> None:
    """Settings resolve workspace_root and apply bounded operational defaults."""
    monkeypatch.delenv("DEVPILOT_GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None, workspace_root=tmp_path)

    assert settings.app_name == "DevPilot"
    assert settings.workspace_root == tmp_path.resolve()
    assert settings.max_agent_steps == 30
    assert settings.max_retries == 3
    assert settings.max_consecutive_planning_failures == 2
    assert settings.require_approval_for_risky_ops is True
    assert settings.is_gemini_configured is False


def test_blank_gemini_key_is_treated_as_unset(tmp_path) -> None:
    """Whitespace-only API keys must normalize to None."""
    settings = Settings(workspace_root=tmp_path, gemini_api_key="   ")

    assert settings.gemini_api_key is None
    assert settings.is_gemini_configured is False


def test_secret_str_does_not_leak_in_string_representation(tmp_path) -> None:
    """SecretStr keeps API keys masked when formatted or logged."""
    secret_value = "AIzaTestSecretValue"
    settings = Settings(workspace_root=tmp_path, gemini_api_key=secret_value)

    assert settings.is_gemini_configured is True
    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)


@pytest.mark.parametrize("invalid_steps", [0, -1, 101])
def test_max_agent_steps_bounds_enforced(tmp_path, invalid_steps: int) -> None:
    """Agent step limits must stay within configured bounds."""
    with pytest.raises(ValidationError):
        Settings(workspace_root=tmp_path, max_agent_steps=invalid_steps)


@pytest.mark.parametrize("invalid_retries", [-1, 11])
def test_max_retries_bounds_enforced(tmp_path, invalid_retries: int) -> None:
    """Retry limits must stay within configured bounds."""
    with pytest.raises(ValidationError):
        Settings(workspace_root=tmp_path, max_retries=invalid_retries)
