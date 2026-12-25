"""Private, durable single-host audit ledger for document-upload events."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AuditStoreUnavailableError(RuntimeError):
    """Raised when a required audit write cannot be committed."""


class UploadAuditEvent(BaseModel):
    """Minimal upload metadata; never contains file contents or credentials."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(default_factory=lambda: str(uuid4()), max_length=64)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    event_type: Literal[
        "upload_attempted", "upload_indexed", "upload_rejected", "upload_failed"
    ]
    request_id: str = Field(min_length=1, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=256)
    owner_id: str = Field(min_length=1, max_length=256)
    file_type: str | None = Field(default=None, max_length=16)
    http_status: int | None = Field(default=None, ge=100, le=599)
    document_id: str | None = Field(default=None, max_length=64)
    chunk_count: int | None = Field(default=None, ge=0)


class PiiSecurityAuditEvent(BaseModel):
    """Privacy-safe PII alert metadata; never contains matched values or text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(default_factory=lambda: str(uuid4()), max_length=64)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    request_id: str = Field(min_length=1, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=256)
    owner_id: str = Field(min_length=1, max_length=256)
    surface: Literal[
        "user_input",
        "conversation_history",
        "retrieved_context",
        "generated_output",
        "document_ingestion",
    ]
    resource_type: Literal["document", "conversation_turn"]
    resource_id: str = Field(min_length=1, max_length=64)
    alert_count: int = Field(ge=1, le=10_000)
    entity_count: int = Field(ge=1, le=100_000)
    entity_types: list[str] = Field(min_length=1, max_length=32)

    @field_validator("entity_types")
    @classmethod
    def validate_entity_types(cls, values: list[str]) -> list[str]:
        normalized = [value.strip() for value in values]
        if any(not re.fullmatch(r"[A-Z0-9_]{1,80}", value) for value in normalized):
            raise ValueError("PII entity types must be uppercase category identifiers")
        return sorted(set(normalized))


class UploadAuditStore(Protocol):
    """Append-only interface consumed by the API boundary."""

    def append(self, event: UploadAuditEvent) -> None:
        """Persist one immutable event or raise when persistence fails."""

    def append_pii_alert(self, event: PiiSecurityAuditEvent) -> None:
        """Persist PII alert metadata or raise when persistence fails."""


class SQLiteUploadAuditStore:
    """Durable local audit ledger with restrictive permissions and retention.

    This is suitable for a single-host deployment. It is not tamper-resistant
    against host administrators and is not a replacement for a centralized,
    access-controlled SIEM or append-only audit service.
    """

    def __init__(self, path: str | Path, *, retention_days: int = 365) -> None:
        if retention_days <= 0:
            raise ValueError("Audit retention_days must be positive")

        self.path = Path(path).expanduser()
        self.retention_days = retention_days
        self._lock = Lock()
        self._closed = False
        self._prepare_private_path()
        self._connection = sqlite3.connect(
            self.path, timeout=5, isolation_level=None, check_same_thread=False
        )
        try:
            self._connection.execute("PRAGMA journal_mode=DELETE")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA secure_delete=ON")
            self._connection.execute("PRAGMA busy_timeout=5000")
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS upload_audit_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    occurred_at TEXT NOT NULL,
                    event_type TEXT NOT NULL CHECK (
                        event_type IN (
                            'upload_attempted', 'upload_indexed',
                            'upload_rejected', 'upload_failed'
                        )
                    ),
                    request_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    file_type TEXT,
                    http_status INTEGER,
                    document_id TEXT,
                    chunk_count INTEGER
                )
                """
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_upload_audit_time "
                "ON upload_audit_events(occurred_at)"
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pii_security_audit_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    occurred_at TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    surface TEXT NOT NULL CHECK (
                        surface IN (
                            'user_input', 'conversation_history',
                            'retrieved_context', 'generated_output',
                            'document_ingestion'
                        )
                    ),
                    resource_type TEXT NOT NULL CHECK (
                        resource_type IN ('document', 'conversation_turn')
                    ),
                    resource_id TEXT NOT NULL,
                    alert_count INTEGER NOT NULL CHECK (alert_count > 0),
                    entity_count INTEGER NOT NULL CHECK (entity_count > 0),
                    entity_types_json TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_pii_security_audit_time "
                "ON pii_security_audit_events(occurred_at)"
            )
            self.cleanup_expired()
        except Exception:
            self._connection.close()
            self._closed = True
            raise

    def _prepare_private_path(self) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.path.parent.is_symlink():
            raise ValueError("Audit database directory cannot be a symlink")
        parent_mode = stat.S_IMODE(self.path.parent.stat().st_mode)
        if parent_mode & 0o077:
            raise ValueError(
                "Audit database directory must not grant group or other access"
            )

        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(self.path, flags, 0o600)
        except FileExistsError:
            metadata = self.path.lstat()
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError("Audit database path must be a regular file")
            if stat.S_IMODE(metadata.st_mode) & 0o077:
                raise ValueError(
                    "Audit database file must not grant group or other access"
                )
        else:
            os.fchmod(descriptor, 0o600)
            os.close(descriptor)

    def append(self, event: UploadAuditEvent) -> None:
        """Commit an event synchronously before returning to the caller."""

        occurred_at = event.occurred_at.astimezone(UTC).isoformat(
            timespec="microseconds"
        )
        values = (
            event.event_id,
            occurred_at,
            event.event_type,
            event.request_id,
            event.tenant_id,
            event.owner_id,
            event.file_type,
            event.http_status,
            event.document_id,
            event.chunk_count,
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.execute(
                    """
                    INSERT INTO upload_audit_events (
                        event_id, occurred_at, event_type, request_id,
                        tenant_id, owner_id, file_type, http_status,
                        document_id, chunk_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )
                self._connection.execute("COMMIT")
            except Exception:
                self._connection.execute("ROLLBACK")
                raise

    def append_pii_alert(self, event: PiiSecurityAuditEvent) -> None:
        """Commit only categorized PII alert metadata, never source content."""

        occurred_at = event.occurred_at.astimezone(UTC).isoformat(
            timespec="microseconds"
        )
        values = (
            event.event_id,
            occurred_at,
            event.request_id,
            event.tenant_id,
            event.owner_id,
            event.surface,
            event.resource_type,
            event.resource_id,
            event.alert_count,
            event.entity_count,
            json.dumps(sorted(set(event.entity_types)), separators=(",", ":")),
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.execute(
                    """
                    INSERT INTO pii_security_audit_events (
                        event_id, occurred_at, request_id, tenant_id, owner_id,
                        surface, resource_type, resource_id, alert_count,
                        entity_count, entity_types_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )
                self._connection.execute("COMMIT")
            except Exception:
                self._connection.execute("ROLLBACK")
                raise

    def cleanup_expired(self) -> int:
        """Delete records older than the configured retention window."""

        cutoff = (datetime.now(UTC) - timedelta(days=self.retention_days)).isoformat(
            timespec="microseconds"
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            cursor = self._connection.execute(
                "DELETE FROM upload_audit_events WHERE occurred_at < ?", (cutoff,)
            )
            pii_cursor = self._connection.execute(
                "DELETE FROM pii_security_audit_events WHERE occurred_at < ?",
                (cutoff,),
            )
            return int(cursor.rowcount) + int(pii_cursor.rowcount)

    def close(self) -> None:
        """Close the underlying SQLite connection exactly once."""

        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True