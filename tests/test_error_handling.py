"""Tests for structured FastAPI error handling."""

from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.config import Settings
from app.main import create_app
from app.models.errors import WorkspaceBoundaryError


class _SamplePayload(BaseModel):
    count: int


def test_not_found_returns_structured_error_envelope(tmp_path) -> None:
    """Unknown routes return consistent ErrorResponse JSON."""
    app = create_app(Settings(environment="test", workspace_root=tmp_path))
    client = TestClient(app)

    response = client.get("/nonexistent-route")

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "HTTP_404"
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_domain_error_returns_configured_status_and_code(tmp_path) -> None:
    """Domain exceptions map cleanly to structured error responses."""
    app = create_app(Settings(environment="test", workspace_root=tmp_path))

    @app.get("/_test/boundary")
    async def trigger_boundary_error() -> None:
        raise WorkspaceBoundaryError("Blocked path escape.", details={"path": "../etc"})

    client = TestClient(app)
    response = client.get("/_test/boundary")

    assert response.status_code == 403
    body = response.json()
    assert body["error"]["code"] == "WORKSPACE_BOUNDARY_VIOLATION"
    assert body["error"]["message"] == "Blocked path escape."
    assert body["error"]["details"] == {"path": "../etc"}
    assert body["request_id"] is not None


def test_request_validation_error_returns_422_envelope(tmp_path) -> None:
    """Invalid request payloads return structured VALIDATION_ERROR response."""
    app = create_app(Settings(environment="test", workspace_root=tmp_path))

    @app.post("/_test/validate")
    async def validate_payload(payload: _SamplePayload) -> dict[str, int]:
        return {"count": payload.count}

    client = TestClient(app)
    response = client.post("/_test/validate", json={"count": "not-an-int"})

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert isinstance(body["error"]["details"], list)


def test_unhandled_exception_does_not_leak_internal_details(tmp_path) -> None:
    """Unexpected exceptions return a sanitized 500 response."""
    app = create_app(Settings(environment="test", workspace_root=tmp_path))

    @app.get("/_test/crash")
    async def crash() -> None:
        raise RuntimeError("sensitive internal connection string")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/_test/crash")

    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert "sensitive internal connection string" not in response.text
