"""Durable storage for local agent devices, pairing codes, and commands.

The store reuses the deployment's existing database: SQLite next to the run
database for local installs, PostgreSQL (psycopg) for the serverless deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

from app.config import Settings
from app.storage.postgres_store import PostgresRunStore, normalize_postgres_url

_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS local_agent_devices (
        device_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        device_name TEXT NOT NULL,
        platform TEXT NOT NULL,
        token_hash TEXT NOT NULL UNIQUE,
        created_at TEXT NOT NULL,
        last_seen TEXT,
        revoked_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_local_agent_devices_owner ON local_agent_devices (owner_id)",
    """
    CREATE TABLE IF NOT EXISTS local_agent_pairing_codes (
        code_hash TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS local_agent_commands (
        command_id TEXT PRIMARY KEY,
        device_id TEXT NOT NULL,
        tool TEXT NOT NULL,
        arguments_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        delivered_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_local_agent_commands_device "
    "ON local_agent_commands (device_id, delivered_at)",
)


def format_timestamp(value: datetime) -> str:
    """Return a fixed-width UTC timestamp string so text comparison is time ordered."""
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")


def parse_timestamp(value: str | None) -> datetime | None:
    """Parse a stored timestamp back into an aware UTC datetime."""
    if not value:
        return None
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class DeviceRecord:
    """Stored device row."""

    device_id: str
    owner_id: str
    device_name: str
    platform: str
    token_hash: str
    created_at: datetime
    last_seen: datetime | None
    revoked_at: datetime | None

    @property
    def revoked(self) -> bool:
        """Return True when the device was revoked by its owner."""
        return self.revoked_at is not None


class SQLiteAgentDatabase:
    """Small SQLite execution wrapper for local installs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()

    def _connect(self) -> sqlite3.Connection:
        # Create the folder only on the first real use, never at app start.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._connect() as conn:
            cursor = conn.execute(sql, tuple(params))
            return cursor.rowcount

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]


class PostgresAgentDatabase:
    """PostgreSQL execution wrapper that shares the run store's database."""

    def __init__(self, database_url: str) -> None:
        self.database_url = normalize_postgres_url(database_url)

    def _connect(self) -> Any:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(
            self.database_url,
            connect_timeout=10,
            row_factory=dict_row,
            prepare_threshold=None,
        )

    @staticmethod
    def _sql(sql: str) -> str:
        return sql.replace("?", "%s")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(self._sql(sql), tuple(params))
                rowcount = cursor.rowcount
            conn.commit()
        return rowcount

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(self._sql(sql), tuple(params))
                rows = cursor.fetchall()
        return [dict(row) for row in rows]


class LocalAgentStore:
    """Thread-safe device, pairing code, and command persistence."""

    def __init__(self, database: SQLiteAgentDatabase | PostgresAgentDatabase) -> None:
        self._database = database
        self._lock = threading.Lock()
        self._schema_ready = False

    def _ensure_schema(self) -> None:
        """Create tables on first use, so app start touches no database or folder."""
        if self._schema_ready:
            return
        for statement in _SCHEMA:
            self._database.execute(statement)
        self._schema_ready = True

    def store_pairing_code(
        self, *, code_hash: str, owner_id: str, now: datetime, expires_at: datetime
    ) -> None:
        """Persist one single-use pairing code."""
        with self._lock:
            self._ensure_schema()
            self._database.execute(
                "DELETE FROM local_agent_pairing_codes WHERE owner_id = ?",
                (owner_id,),
            )
            self._database.execute(
                "INSERT INTO local_agent_pairing_codes "
                "(code_hash, owner_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (code_hash, owner_id, format_timestamp(now), format_timestamp(expires_at)),
            )

    def consume_pairing_code(self, *, code_hash: str, now: datetime) -> str | None:
        """Delete the code and return its owner when it is valid and unexpired."""
        with self._lock:
            self._ensure_schema()
            rows = self._database.query(
                "SELECT owner_id FROM local_agent_pairing_codes "
                "WHERE code_hash = ? AND expires_at >= ?",
                (code_hash, format_timestamp(now)),
            )
            if not rows:
                return None
            removed = self._database.execute(
                "DELETE FROM local_agent_pairing_codes WHERE code_hash = ?",
                (code_hash,),
            )
            if removed != 1:
                return None
        return str(rows[0]["owner_id"])

    def create_device(
        self,
        *,
        device_id: str,
        owner_id: str,
        device_name: str,
        platform: str,
        token_hash: str,
        now: datetime,
    ) -> DeviceRecord:
        """Insert a paired device and return its stored record."""
        with self._lock:
            self._ensure_schema()
            self._database.execute(
                "INSERT INTO local_agent_devices "
                "(device_id, owner_id, device_name, platform, token_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    device_id,
                    owner_id,
                    device_name,
                    platform,
                    token_hash,
                    format_timestamp(now),
                ),
            )
        return DeviceRecord(
            device_id=device_id,
            owner_id=owner_id,
            device_name=device_name,
            platform=platform,
            token_hash=token_hash,
            created_at=now,
            last_seen=None,
            revoked_at=None,
        )

    def find_device_by_token(self, token_hash: str) -> DeviceRecord | None:
        """Look up a device by the hash of its long-lived token."""
        with self._lock:
            self._ensure_schema()
            rows = self._database.query(
                "SELECT * FROM local_agent_devices WHERE token_hash = ?", (token_hash,)
            )
        return _device_from_row(rows[0]) if rows else None

    def touch_device(self, device_id: str, now: datetime) -> None:
        """Record a heartbeat time."""
        with self._lock:
            self._ensure_schema()
            self._database.execute(
                "UPDATE local_agent_devices SET last_seen = ? WHERE device_id = ?",
                (format_timestamp(now), device_id),
            )

    def list_devices(self, owner_id: str) -> list[DeviceRecord]:
        """Return every device owned by one user, newest first."""
        with self._lock:
            self._ensure_schema()
            rows = self._database.query(
                "SELECT * FROM local_agent_devices WHERE owner_id = ? "
                "ORDER BY created_at DESC",
                (owner_id,),
            )
        return [_device_from_row(row) for row in rows]

    def get_device(self, owner_id: str, device_id: str) -> DeviceRecord | None:
        """Return one device only when the requesting user owns it."""
        with self._lock:
            self._ensure_schema()
            rows = self._database.query(
                "SELECT * FROM local_agent_devices WHERE device_id = ? AND owner_id = ?",
                (device_id, owner_id),
            )
        return _device_from_row(rows[0]) if rows else None

    def revoke_device(self, owner_id: str, device_id: str, now: datetime) -> bool:
        """Revoke an owned device. Revocation is idempotent."""
        with self._lock:
            self._ensure_schema()
            changed = self._database.execute(
                "UPDATE local_agent_devices SET revoked_at = COALESCE(revoked_at, ?) "
                "WHERE device_id = ? AND owner_id = ?",
                (format_timestamp(now), device_id, owner_id),
            )
        return changed == 1

    def queue_command(
        self, *, command_id: str, device_id: str, tool: str, arguments: dict[str, Any],
        now: datetime,
    ) -> None:
        """Queue a command that the device reads on its next heartbeat."""
        with self._lock:
            self._ensure_schema()
            self._database.execute(
                "INSERT INTO local_agent_commands "
                "(command_id, device_id, tool, arguments_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (command_id, device_id, tool, json.dumps(arguments), format_timestamp(now)),
            )

    def take_pending_commands(self, device_id: str, now: datetime) -> list[dict[str, Any]]:
        """Return undelivered commands once and mark them delivered."""
        with self._lock:
            self._ensure_schema()
            rows = self._database.query(
                "SELECT * FROM local_agent_commands "
                "WHERE device_id = ? AND delivered_at IS NULL ORDER BY created_at",
                (device_id,),
            )
            for row in rows:
                self._database.execute(
                    "UPDATE local_agent_commands SET delivered_at = ? WHERE command_id = ?",
                    (format_timestamp(now), row["command_id"]),
                )
        return [
            {
                "id": row["command_id"],
                "tool": row["tool"],
                "arguments": json.loads(row["arguments_json"] or "{}"),
            }
            for row in rows
        ]


def _device_from_row(row: dict[str, Any]) -> DeviceRecord:
    return DeviceRecord(
        device_id=row["device_id"],
        owner_id=row["owner_id"],
        device_name=row["device_name"],
        platform=row["platform"],
        token_hash=row["token_hash"],
        created_at=parse_timestamp(row["created_at"]) or datetime.now(timezone.utc),
        last_seen=parse_timestamp(row.get("last_seen")),
        revoked_at=parse_timestamp(row.get("revoked_at")),
    )


def build_local_agent_store(settings: Settings, run_store: Any | None = None) -> LocalAgentStore:
    """Create the device store that matches the deployment's storage backend."""
    if isinstance(run_store, PostgresRunStore):
        database_url = settings.database_url
        if database_url is not None and database_url.get_secret_value().strip():
            return LocalAgentStore(PostgresAgentDatabase(database_url.get_secret_value()))
        return LocalAgentStore(PostgresAgentDatabase(run_store.database_url))
    db_path = settings.workspace_root / ".devpilot" / "local_agent.db"
    return LocalAgentStore(SQLiteAgentDatabase(db_path))
