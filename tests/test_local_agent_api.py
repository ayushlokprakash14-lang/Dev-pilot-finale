"""Tests for local agent pairing, heartbeat, revoke, and device isolation."""

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.config import Settings
from app.local_agent import OFFLINE_AFTER_SECONDS, PAIRING_CODE_TTL_SECONDS
from app.main import create_app

DEVICE_HEADER = "X-DevPilot-Device-Token"


class _Clock:
    """Deterministic clock so online/offline checks need no sleeping."""

    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _app(tmp_path, *, clock=None, token: str | None = None):
    settings = Settings(
        environment="test",
        workspace_root=tmp_path,
        gemini_api_key=None,
        api_auth_token=token,
    )
    return create_app(settings, local_agent_clock=clock)


def _user_headers(token: str | None) -> dict[str, str]:
    return {"X-DevPilot-Token": token} if token else {}


def _create_code(client: TestClient, token: str | None = None) -> str:
    response = client.post(
        "/api/v1/local-agent/pairing-codes", headers=_user_headers(token)
    )
    assert response.status_code == 201
    return response.json()["code"]


def _pair(client: TestClient, token: str | None = None) -> dict:
    code = _create_code(client, token)
    response = client.post(
        "/api/v1/local-agent/pair",
        json={"code": code, "device_name": "Windows laptop", "platform": "Windows"},
    )
    assert response.status_code == 200
    return response.json()


def _devices(client: TestClient, token: str | None = None) -> list[dict]:
    response = client.get("/api/v1/local-agent/devices", headers=_user_headers(token))
    assert response.status_code == 200
    return response.json()["devices"]


def test_pairing_code_pairs_once_and_cannot_be_reused(tmp_path) -> None:
    """A valid code pairs one device; a second use of the same code fails."""
    client = TestClient(_app(tmp_path))
    code = _create_code(client)

    first = client.post(
        "/api/v1/local-agent/pair",
        json={"code": code, "device_name": "Laptop", "platform": "Windows"},
    )
    second = client.post(
        "/api/v1/local-agent/pair",
        json={"code": code, "device_name": "Laptop", "platform": "Windows"},
    )

    assert first.status_code == 200
    assert first.json()["device_token"]
    assert second.status_code == 400
    assert second.json()["error"]["code"] == "INVALID_PAIRING_CODE"


def test_expired_pairing_code_is_rejected(tmp_path) -> None:
    """A code older than its TTL cannot pair a device."""
    clock = _Clock()
    client = TestClient(_app(tmp_path, clock=clock))
    code = _create_code(client)
    clock.advance(PAIRING_CODE_TTL_SECONDS + 1)

    response = client.post(
        "/api/v1/local-agent/pair",
        json={"code": code, "device_name": "Laptop", "platform": "Windows"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_PAIRING_CODE"


def test_bad_token_gets_401(tmp_path) -> None:
    """An unknown device token is refused on heartbeat."""
    client = TestClient(_app(tmp_path))

    response = client.post(
        "/api/v1/local-agent/heartbeat", headers={DEVICE_HEADER: "not-a-real-token"}
    )
    missing = client.post("/api/v1/local-agent/heartbeat")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"
    assert missing.status_code == 401


def test_revoke_makes_the_next_heartbeat_fail(tmp_path) -> None:
    """Revoking a device stops its next heartbeat at once."""
    client = TestClient(_app(tmp_path))
    paired = _pair(client)
    headers = {DEVICE_HEADER: paired["device_token"]}

    assert client.post("/api/v1/local-agent/heartbeat", headers=headers).status_code == 200
    revoke = client.post(f"/api/v1/local-agent/devices/{paired['device_id']}/revoke")
    after = client.post("/api/v1/local-agent/heartbeat", headers=headers)

    assert revoke.status_code == 200
    assert revoke.json()["revoked"] is True
    assert after.status_code == 401
    assert after.json()["error"]["code"] == "UNAUTHORIZED"


def test_other_user_cannot_see_or_command_device(tmp_path) -> None:
    """A second user neither sees nor revokes nor commands the first user's device."""
    owner_client = TestClient(_app(tmp_path, token="token-owner"))
    other_client = TestClient(_app(tmp_path, token="token-other"))
    paired = _pair(owner_client, "token-owner")

    assert _devices(other_client, "token-other") == []
    revoke = other_client.post(
        f"/api/v1/local-agent/devices/{paired['device_id']}/revoke",
        headers=_user_headers("token-other"),
    )
    queue = other_client.post(
        f"/api/v1/local-agent/devices/{paired['device_id']}/commands",
        json={"tool": "list_files", "arguments": {"path": "."}},
        headers=_user_headers("token-other"),
    )
    own_devices = _devices(owner_client, "token-owner")

    assert revoke.status_code == 404
    assert queue.status_code == 404
    assert [device["id"] for device in own_devices] == [paired["device_id"]]


def test_device_is_online_then_offline_after_60_seconds(tmp_path) -> None:
    """Online state flips to offline with no heartbeat for 60 seconds."""
    clock = _Clock()
    client = TestClient(_app(tmp_path, clock=clock))
    paired = _pair(client)

    client.post(
        "/api/v1/local-agent/heartbeat",
        headers={DEVICE_HEADER: paired["device_token"]},
    )
    online = _devices(client)[0]

    clock.advance(OFFLINE_AFTER_SECONDS + 1)
    offline = _devices(client)[0]

    assert online["online"] is True
    assert offline["online"] is False
    assert offline["last_seen"] is not None


def test_devices_survive_a_restart(tmp_path) -> None:
    """Devices are persisted, so a new app instance still lists them."""
    first = TestClient(_app(tmp_path))
    paired = _pair(first)

    restarted = TestClient(_app(tmp_path))
    devices = _devices(restarted)

    assert [device["id"] for device in devices] == [paired["device_id"]]
    assert devices[0]["name"] == "Windows laptop"


def test_heartbeat_delivers_a_queued_command_once(tmp_path) -> None:
    """The next heartbeat receives the queued list_files command exactly once."""
    client = TestClient(_app(tmp_path))
    paired = _pair(client)
    headers = {DEVICE_HEADER: paired["device_token"]}

    queued = client.post(
        f"/api/v1/local-agent/devices/{paired['device_id']}/commands",
        json={"tool": "list_files", "arguments": {"path": "."}},
    )
    first = client.post("/api/v1/local-agent/heartbeat", headers=headers)
    second = client.post("/api/v1/local-agent/heartbeat", headers=headers)

    assert queued.status_code == 200
    commands = first.json()["commands"]
    assert len(commands) == 1
    assert commands[0]["tool"] == "list_files"
    assert commands[0]["arguments"] == {"path": "."}
    assert second.json()["commands"] == []
