"""Tests for the GET /health endpoint and request ID middleware."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_returns_ok_without_gemini_key(tmp_path) -> None:
    """Health endpoint returns expected schema and reports unconfigured Gemini."""
    settings = Settings(environment="test", workspace_root=tmp_path, gemini_api_key=None)
    client = TestClient(create_app(settings))

    response = client.get("/health")

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "DevPilot"
    assert payload["version"] == settings.app_version
    assert payload["environment"] == "test"
    assert payload["gemini_configured"] is False
    assert "timestamp" in payload


def test_health_never_exposes_gemini_api_key(tmp_path) -> None:
    """Health endpoint must report readiness boolean without leaking the secret."""
    secret_value = "super-secret-gemini-key-12345"
    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        gemini_api_key=secret_value,
    )
    client = TestClient(create_app(settings))

    response = client.get("/health", headers={"X-Request-ID": "req-health-001"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-health-001"
    assert response.json()["gemini_configured"] is True
    assert secret_value not in response.text
