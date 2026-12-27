"""Private, durable single-host audit ledger for document-upload events."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import sqlite3
import stat
import tempfile
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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


def _validate_private_database_path(path: Path, *, create_parent: bool) -> None:
    """Require a regular 0600 database inside an owner-only directory."""

    if create_parent:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise ValueError("Audit database directory must be a real directory")
    if stat.S_IMODE(path.parent.stat().st_mode) & 0o077:
        raise ValueError("Audit database directory must not grant group or other access")
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("Audit database path must be a regular file")
    if stat.S_IMODE(metadata.st_mode) & 0o077:
        raise ValueError("Audit database file must not grant group or other access")


def verify_audit_database(path: str | Path) -> dict[str, int]:
    """Verify a private audit DB and return table counts without reading event data."""

    database = Path(path).expanduser()
    _validate_private_database_path(database, create_parent=False)
    if not database.is_file():
        raise ValueError("Audit database does not exist")

    required_columns = {
        "upload_audit_events": {
            "sequence", "event_id", "occurred_at", "event_type", "request_id",
            "tenant_id", "owner_id", "file_type", "http_status", "document_id",
            "chunk_count",
        },
        "pii_security_audit_events": {
            "sequence", "event_id", "occurred_at", "request_id", "tenant_id",
            "owner_id", "surface", "resource_type", "resource_id", "alert_count",
            "entity_count", "entity_types_json",
        },
        "pii_audit_outbox": {
            "event_id", "occurred_at", "payload_json", "attempts",
            "next_attempt_at", "locked_until", "delivered_at", "dead_lettered_at",
            "last_error_type",
        },
    }
    uri = f"{database.resolve().as_uri()}?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()
            if integrity != ("ok",):
                raise ValueError("Audit database integrity check failed")
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            counts: dict[str, int] = {}
            for table, expected_columns in required_columns.items():
                if table not in tables:
                    raise ValueError(f"Audit database is missing required table: {table}")
                actual_columns = {
                    row[1] for row in connection.execute(f"PRAGMA table_info({table})")
                }
                if not expected_columns.issubset(actual_columns):
                    raise ValueError(f"Audit database schema is incomplete: {table}")
                counts[table] = int(
                    connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                )
            return counts
    except sqlite3.DatabaseError as exc:
        raise ValueError("Audit database is unreadable or failed integrity verification") from exc


def backup_audit_database(
    source: str | Path, destination: str | Path, *, overwrite: bool = False
) -> Path:
    """Create a consistent, atomic SQLite backup with restrictive permissions.

    The SQLite backup API is used instead of copying the live database file.
    The destination is written to a private temporary file and atomically
    installed only after SQLite integrity and schema checks pass.
    """

    source_path = Path(source).expanduser()
    destination_path = Path(destination).expanduser()
    _validate_private_database_path(source_path, create_parent=False)
    if not source_path.is_file():
        raise ValueError("Source audit database does not exist")
    _validate_private_database_path(destination_path, create_parent=True)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Audit database backup destination must differ from source")
    destination_exists = destination_path.exists() or destination_path.is_symlink()
    if destination_exists and not overwrite:
        raise FileExistsError(
            "Audit database backup destination already exists; use --replace to replace it"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.", suffix=".tmp", dir=destination_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    source_uri = f"{source_path.resolve().as_uri()}?mode=ro"
    try:
        with (
            closing(sqlite3.connect(source_uri, uri=True, timeout=5)) as source_connection,
            closing(sqlite3.connect(temporary_path, timeout=5)) as backup_connection,
        ):
            source_connection.backup(backup_connection, pages=128, sleep=0.05)
            integrity = backup_connection.execute("PRAGMA integrity_check").fetchone()
            if integrity != ("ok",):
                raise RuntimeError("SQLite backup failed its integrity check")
        os.chmod(temporary_path, 0o600)
        verify_audit_database(temporary_path)
        file_descriptor = os.open(
            temporary_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            os.fsync(file_descriptor)
        finally:
            os.close(file_descriptor)
        if overwrite:
            os.replace(temporary_path, destination_path)
        else:
            # A hard link provides atomic no-clobber installation. Two backup
            # jobs racing for the same name cannot silently replace one another.
            os.link(temporary_path, destination_path, follow_symlinks=False)
            temporary_path.unlink()
        directory_descriptor = os.open(
            destination_path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        )
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary_path.unlink(missing_ok=True)

    return destination_path


class AuditBackupManifest(BaseModel):
    """Bounded, privacy-safe checksum metadata for one audit snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_version: Literal[1] = 1
    created_at: datetime
    database_name: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    table_counts: dict[str, int]
    signature_algorithm: Literal["ed25519"] | None = None
    signature_key_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
    )
    signature: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def validate_signature_metadata(self) -> AuditBackupManifest:
        values = (
            self.signature_algorithm,
            self.signature_key_id,
            self.signature,
        )
        if any(value is not None for value in values) and not all(
            value is not None for value in values
        ):
            raise ValueError("Audit backup signature metadata must be complete")
        if self.signature is not None:
            try:
                signature_bytes = base64.b64decode(self.signature, validate=True)
            except ValueError as exc:
                raise ValueError("Audit backup signature is not valid base64") from exc
            if len(signature_bytes) != 64:
                raise ValueError("Ed25519 audit backup signatures must be 64 bytes")
        return self


def _audit_backup_manifest_path(database: Path) -> Path:
    return database.with_name(f"{database.name}.manifest.json")


def _hash_private_audit_database(path: Path) -> tuple[int, str]:
    """Return size and SHA-256 from an opened regular private file descriptor."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
            raise ValueError("Audit backup file must be regular and owner-only")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return metadata.st_size, digest
    finally:
        os.close(descriptor)


def _read_owner_only_key_file(path: str | Path) -> bytes:
    """Read a small regular key file without following symlinks."""

    key_path = Path(path).expanduser()
    _validate_private_database_path(key_path, create_parent=False)
    descriptor = os.open(
        key_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
            raise ValueError("Audit manifest key file must be regular and owner-only")
        if metadata.st_size > 16_384:
            raise ValueError("Audit manifest key file exceeds the supported size")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            contents = stream.read(16_385)
        if len(contents) > 16_384:
            raise ValueError("Audit manifest key file exceeds the supported size")
        return contents
    finally:
        os.close(descriptor)


def _load_ed25519_private_key(path: str | Path) -> Ed25519PrivateKey:
    key_data = _read_owner_only_key_file(path)
    try:
        key = serialization.load_pem_private_key(key_data, password=None)
    except (TypeError, ValueError) as exc:
        raise ValueError("Audit manifest signing key must be an unencrypted PEM key") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError("Audit manifest signing key must use Ed25519")
    return key


def _load_ed25519_public_key(path: str | Path) -> Ed25519PublicKey:
    key_data = _read_owner_only_key_file(path)
    try:
        key = serialization.load_pem_public_key(key_data)
    except (TypeError, ValueError) as exc:
        raise ValueError("Audit manifest verification key must be a PEM public key") from exc
    if not isinstance(key, Ed25519PublicKey):
        raise TypeError("Audit manifest verification key must use Ed25519")
    return key


def _manifest_signing_payload(values: dict[str, object]) -> bytes:
    return json.dumps(
        values, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def create_audit_backup_manifest(
    database: str | Path,
    manifest_path: str | Path | None = None,
    *,
    overwrite: bool = False,
    signing_key_path: str | Path | None = None,
    key_id: str | None = None,
) -> Path:
    """Create an atomic private manifest for a verified audit backup.

    The manifest contains no event data or database path. A signing key is
    optional, but the key ID must be supplied with it. Verification requires
    the corresponding trusted public key and expected key ID.
    """

    if (signing_key_path is None) != (key_id is None):
        raise ValueError("Signing a manifest requires both a private key and key ID")
    if key_id is not None and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", key_id
    ):
        raise ValueError("Audit manifest key ID has an invalid format")

    database_path = Path(database).expanduser()
    table_counts = verify_audit_database(database_path)
    size_bytes, digest = _hash_private_audit_database(database_path)
    destination = (
        Path(manifest_path).expanduser()
        if manifest_path is not None
        else _audit_backup_manifest_path(database_path)
    )
    _validate_private_database_path(destination, create_parent=False)
    if destination.resolve() == database_path.resolve():
        raise ValueError("Audit backup manifest path must differ from the database")
    if (destination.exists() or destination.is_symlink()) and not overwrite:
        raise FileExistsError("Audit backup manifest already exists")

    manifest = AuditBackupManifest(
        created_at=datetime.now(UTC),
        database_name=database_path.name,
        size_bytes=size_bytes,
        sha256=digest,
        table_counts=table_counts,
    )
    if signing_key_path is not None and key_id is not None:
        private_key = _load_ed25519_private_key(signing_key_path)
        signing_values = manifest.model_dump(mode="json")
        signing_values.pop("signature")
        signing_values["signature_algorithm"] = "ed25519"
        signing_values["signature_key_id"] = key_id
        signature = base64.b64encode(
            private_key.sign(_manifest_signing_payload(signing_values))
        ).decode("ascii")
        manifest = AuditBackupManifest(
            **signing_values,
            signature=signature,
        )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(manifest.model_dump_json(indent=2))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary_path, destination)
        else:
            os.link(temporary_path, destination, follow_symlinks=False)
            temporary_path.unlink()
        directory_descriptor = os.open(
            destination.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        )
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary_path.unlink(missing_ok=True)

    return destination


def verify_audit_backup_manifest(
    database: str | Path,
    manifest_path: str | Path | None = None,
    *,
    verification_key_path: str | Path | None = None,
    expected_key_id: str | None = None,
    require_signature: bool = False,
) -> dict[str, int]:
    """Verify backup integrity and, when signed, a trusted Ed25519 signature."""

    if (verification_key_path is None) != (expected_key_id is None):
        raise ValueError("Manifest verification requires both a public key and expected key ID")
    if require_signature and verification_key_path is None:
        raise ValueError(
            "Signature-required verification needs a trusted public key and expected key ID"
        )

    database_path = Path(database).expanduser()
    manifest_file = (
        Path(manifest_path).expanduser()
        if manifest_path is not None
        else _audit_backup_manifest_path(database_path)
    )
    _validate_private_database_path(manifest_file, create_parent=False)
    if manifest_file.resolve() == database_path.resolve():
        raise ValueError("Audit backup manifest path must differ from the database")
    descriptor = os.open(
        manifest_file, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
            raise ValueError("Audit backup manifest must be regular and owner-only")
        with os.fdopen(descriptor, "r", encoding="utf-8", closefd=False) as stream:
            raw_manifest = stream.read(65_537)
        if len(raw_manifest) > 65_536:
            raise ValueError("Audit backup manifest exceeds the supported size")
    finally:
        os.close(descriptor)

    try:
        manifest = AuditBackupManifest.model_validate_json(raw_manifest)
    except ValueError as exc:
        raise ValueError("Audit backup manifest is invalid") from exc

    table_counts = verify_audit_database(database_path)
    size_bytes, digest = _hash_private_audit_database(database_path)
    if (
        manifest.database_name != database_path.name
        or manifest.size_bytes != size_bytes
        or not hmac.compare_digest(manifest.sha256, digest)
        or manifest.table_counts != table_counts
    ):
        raise ValueError("Audit backup does not match its integrity manifest")

    if manifest.signature is None:
        if require_signature:
            raise ValueError("Audit backup manifest signature is required")
        if verification_key_path is not None or expected_key_id is not None:
            raise ValueError("Audit backup manifest is unsigned")
    else:
        if verification_key_path is None or expected_key_id is None:
            raise ValueError(
                "Signed audit backup manifest requires a trusted public key and expected key ID"
            )
        if manifest.signature_key_id != expected_key_id:
            raise ValueError("Audit backup manifest signing key ID does not match")
        public_key = _load_ed25519_public_key(verification_key_path)
        signing_values = manifest.model_dump(mode="json", exclude={"signature"})
        try:
            public_key.verify(
                base64.b64decode(manifest.signature, validate=True),
                _manifest_signing_payload(signing_values),
            )
        except (InvalidSignature, ValueError) as exc:
            raise ValueError("Audit backup manifest signature verification failed") from exc
    return table_counts


def restore_audit_database(
    backup: str | Path,
    destination: str | Path,
    *,
    overwrite: bool = False,
    manifest_path: str | Path | None = None,
    verification_key_path: str | Path | None = None,
    expected_key_id: str | None = None,
    require_signature: bool = False,
) -> Path:
    """Stage, verify and atomically install the exact audit backup bytes.

    The caller must stop every API process and audit forwarder using the
    destination first. Existing SQLite sidecar files are rejected so an old
    WAL, shared-memory or rollback-journal file cannot be applied to the newly
    installed database. Existing database replacement is opt-in. When a
    manifest is supplied, the staged byte-for-byte copy is verified before
    installation so the bytes installed are the bytes covered by its digest
    and optional Ed25519 signature.
    """

    if (verification_key_path is None) != (expected_key_id is None):
        raise ValueError("Manifest verification requires both a public key and expected key ID")
    if manifest_path is None and verification_key_path is not None:
        raise ValueError("A trusted verification key requires a backup manifest")
    if require_signature and manifest_path is None:
        raise ValueError("Signature-required restore requires a backup manifest")
    if require_signature and verification_key_path is None:
        raise ValueError(
            "Signature-required restore needs a trusted public key and expected key ID"
        )

    backup_path = Path(backup).expanduser()
    destination_path = Path(destination).expanduser()
    _validate_private_database_path(backup_path, create_parent=False)
    # Reject an invalid source before creating the destination directory. The
    # staged copy is verified again below and is the only file installed.
    verify_audit_database(backup_path)
    _validate_private_database_path(destination_path, create_parent=True)
    if (destination_path.exists() or destination_path.is_symlink()) and not overwrite:
        raise FileExistsError("Audit database restore destination already exists")
    if backup_path.resolve() == destination_path.resolve():
        raise ValueError("Audit restore source and destination must differ")

    sidecars = [
        Path(f"{destination_path}{suffix}")
        for suffix in ("-wal", "-shm", "-journal")
    ]
    present_sidecars = [
        sidecar.name
        for sidecar in sidecars
        if sidecar.exists() or sidecar.is_symlink()
    ]
    if present_sidecars:
        raise ValueError(
            "Audit restore destination has SQLite sidecar files; stop all users "
            "and resolve them before restoring"
        )

    staging_directory = Path(
        tempfile.mkdtemp(
            prefix=f".{destination_path.name}.restore-",
            dir=destination_path.parent,
        )
    )
    candidate_path = staging_directory / backup_path.name
    temporary_copy_path: Path | None = None
    source_descriptor: int | None = None
    temporary_descriptor: int | None = None
    try:
        source_descriptor = os.open(
            backup_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        )
        source_before = os.fstat(source_descriptor)
        if (
            not stat.S_ISREG(source_before.st_mode)
            or stat.S_IMODE(source_before.st_mode) & 0o077
        ):
            raise ValueError("Audit backup file must be regular and owner-only")

        temporary_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".audit-restore-", suffix=".tmp", dir=staging_directory
        )
        temporary_copy_path = Path(temporary_name)
        output_stream = os.fdopen(temporary_descriptor, "wb")
        temporary_descriptor = None
        with output_stream as target_stream:
            with os.fdopen(source_descriptor, "rb", closefd=False) as source_stream:
                shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)
            os.fchmod(target_stream.fileno(), 0o600)
            target_stream.flush()
            os.fsync(target_stream.fileno())

        source_after = os.fstat(source_descriptor)
        source_identity_before = (
            source_before.st_dev,
            source_before.st_ino,
            source_before.st_size,
            source_before.st_mtime_ns,
            source_before.st_ctime_ns,
        )
        source_identity_after = (
            source_after.st_dev,
            source_after.st_ino,
            source_after.st_size,
            source_after.st_mtime_ns,
            source_after.st_ctime_ns,
        )
        if source_identity_before != source_identity_after:
            raise ValueError("Audit backup changed while it was being staged")

        os.replace(temporary_copy_path, candidate_path)
        temporary_copy_path = None

        if manifest_path is None:
            verify_audit_database(candidate_path)
        else:
            verify_audit_backup_manifest(
                candidate_path,
                manifest_path,
                verification_key_path=verification_key_path,
                expected_key_id=expected_key_id,
                require_signature=require_signature,
            )

        # The candidate lives in a private directory on the destination
        # filesystem. Link for no-clobber semantics or replace only with the
        # caller's explicit overwrite acknowledgement.
        if overwrite:
            os.replace(candidate_path, destination_path)
        else:
            os.link(candidate_path, destination_path, follow_symlinks=False)
            candidate_path.unlink()

        directory_descriptor = os.open(
            destination_path.parent,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
        return destination_path
    finally:
        if source_descriptor is not None:
            os.close(source_descriptor)
        if temporary_descriptor is not None:
            os.close(temporary_descriptor)
        if temporary_copy_path is not None:
            temporary_copy_path.unlink(missing_ok=True)
        candidate_path.unlink(missing_ok=True)
        staging_directory.rmdir()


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
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pii_audit_outbox (
                    event_id TEXT PRIMARY KEY,
                    occurred_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
                    next_attempt_at TEXT NOT NULL,
                    locked_until TEXT,
                    delivered_at TEXT,
                    dead_lettered_at TEXT,
                    last_error_type TEXT
                )
                """
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_pii_audit_outbox_pending "
                "ON pii_audit_outbox(next_attempt_at, locked_until) "
                "WHERE delivered_at IS NULL AND dead_lettered_at IS NULL"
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

    def claim_pii_audit_batch(
        self,
        *,
        limit: int = 50,
        lease_seconds: int = 60,
    ) -> list[PiiSecurityAuditEvent]:
        """Atomically lease pending PII events for at-least-once delivery."""

        if not 1 <= limit <= 500:
            raise ValueError("PII audit batch limit must be between 1 and 500")
        if not 1 <= lease_seconds <= 3_600:
            raise ValueError("PII audit lease_seconds must be between 1 and 3600")
        now = datetime.now(UTC)
        now_text = now.isoformat(timespec="microseconds")
        lease_text = (now + timedelta(seconds=lease_seconds)).isoformat(
            timespec="microseconds"
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                rows = self._connection.execute(
                    """
                    SELECT event_id, payload_json
                    FROM pii_audit_outbox
                    WHERE delivered_at IS NULL
                      AND dead_lettered_at IS NULL
                      AND next_attempt_at <= ?
                      AND (locked_until IS NULL OR locked_until <= ?)
                    ORDER BY occurred_at, event_id
                    LIMIT ?
                    """,
                    (now_text, now_text, limit),
                ).fetchall()
                for event_id, _payload in rows:
                    self._connection.execute(
                        """
                        UPDATE pii_audit_outbox
                        SET locked_until = ?, attempts = attempts + 1
                        WHERE event_id = ?
                        """,
                        (lease_text, event_id),
                    )
                self._connection.execute("COMMIT")
            except Exception:
                self._connection.execute("ROLLBACK")
                raise
        return [
            PiiSecurityAuditEvent.model_validate_json(payload)
            for _event_id, payload in rows
        ]

    def mark_pii_audit_delivered(self, event_id: str) -> None:
        """Mark a remotely acknowledged event as delivered."""

        delivered_at = datetime.now(UTC).isoformat(timespec="microseconds")
        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            cursor = self._connection.execute(
                """
                UPDATE pii_audit_outbox
                SET delivered_at = ?, locked_until = NULL, last_error_type = NULL
                WHERE event_id = ? AND delivered_at IS NULL
                  AND dead_lettered_at IS NULL
                """,
                (delivered_at, event_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(
                    "PII audit outbox event was not found or was already delivered"
                )

    def release_pii_audit_lease(self, event_id: str) -> None:
        """Release a claimed event that was not attempted before shutdown."""

        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            cursor = self._connection.execute(
                """
                UPDATE pii_audit_outbox
                SET locked_until = NULL, attempts = MAX(0, attempts - 1)
                WHERE event_id = ? AND delivered_at IS NULL
                  AND dead_lettered_at IS NULL AND locked_until IS NOT NULL
                """,
                (event_id,),
            )
            if cursor.rowcount != 1:
                raise KeyError("PII audit outbox lease was not found")

    def mark_pii_audit_delivery_failed(
        self,
        event_id: str,
        *,
        error_type: str,
        max_attempts: int = 8,
    ) -> bool:
        """Schedule exponential retry or dead-letter after the configured limit."""

        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        safe_error_type = (
            error_type
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]{0,79}", error_type)
            else "UnknownError"
        )
        now = datetime.now(UTC)
        now_text = now.isoformat(timespec="microseconds")
        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            row = self._connection.execute(
                "SELECT attempts, delivered_at, dead_lettered_at "
                "FROM pii_audit_outbox WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if row is None or row[1] is not None or row[2] is not None:
                raise KeyError("PII audit outbox event is not pending")
            attempts = int(row[0])
            if attempts >= max_attempts:
                self._connection.execute(
                    """
                    UPDATE pii_audit_outbox
                    SET dead_lettered_at = ?, locked_until = NULL,
                        last_error_type = ?
                    WHERE event_id = ?
                    """,
                    (now_text, safe_error_type, event_id),
                )
                return True
            delay_seconds = min(2 ** max(0, attempts - 1), 300)
            next_attempt_at = (now + timedelta(seconds=delay_seconds)).isoformat(
                timespec="microseconds"
            )
            self._connection.execute(
                """
                UPDATE pii_audit_outbox
                SET next_attempt_at = ?, locked_until = NULL, last_error_type = ?
                WHERE event_id = ?
                """,
                (next_attempt_at, safe_error_type, event_id),
            )
            return False

    def redrive_dead_lettered_pii_audit(
        self, *, event_id: str | None = None
    ) -> int:
        """Requeue dead-lettered events after an operator resolves the cause.

        The immutable event ID and payload are retained so the receiver's
        idempotency contract still protects events it may have accepted before
        the original acknowledgement was lost.
        """

        now_text = datetime.now(UTC).isoformat(timespec="microseconds")
        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            if event_id is None:
                cursor = self._connection.execute(
                    """
                    UPDATE pii_audit_outbox
                    SET attempts = 0, next_attempt_at = ?, locked_until = NULL,
                        dead_lettered_at = NULL, last_error_type = NULL
                    WHERE dead_lettered_at IS NOT NULL AND delivered_at IS NULL
                    """,
                    (now_text,),
                )
            else:
                cursor = self._connection.execute(
                    """
                    UPDATE pii_audit_outbox
                    SET attempts = 0, next_attempt_at = ?, locked_until = NULL,
                        dead_lettered_at = NULL, last_error_type = NULL
                    WHERE event_id = ? AND dead_lettered_at IS NOT NULL
                      AND delivered_at IS NULL
                    """,
                    (now_text, event_id),
                )
            return int(cursor.rowcount)

    def pii_audit_delivery_stats(self) -> dict[str, int | None]:
        """Return aggregate delivery metrics without exposing event-level data."""

        now = datetime.now(UTC)
        now_text = now.isoformat(timespec="microseconds")
        with self._lock:
            if self._closed:
                raise RuntimeError("Audit store is closed")
            row = self._connection.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN delivered_at IS NOT NULL THEN 1 ELSE 0 END),
                    SUM(CASE WHEN dead_lettered_at IS NOT NULL THEN 1 ELSE 0 END),
                    SUM(CASE WHEN delivered_at IS NULL
                              AND dead_lettered_at IS NULL THEN 1 ELSE 0 END),
                    SUM(CASE WHEN delivered_at IS NULL AND dead_lettered_at IS NULL
                              AND locked_until > ? THEN 1 ELSE 0 END),
                    MIN(CASE WHEN delivered_at IS NULL AND dead_lettered_at IS NULL
                             THEN occurred_at END),
                    MIN(dead_lettered_at),
                    MAX(delivered_at),
                    SUM(CASE WHEN delivered_at IS NULL AND dead_lettered_at IS NULL
                              AND next_attempt_at <= ?
                              AND (locked_until IS NULL OR locked_until <= ?)
                             THEN 1 ELSE 0 END),
                    SUM(CASE WHEN delivered_at IS NULL AND dead_lettered_at IS NULL
                              AND locked_until IS NOT NULL AND locked_until <= ?
                             THEN 1 ELSE 0 END)
                FROM pii_audit_outbox
                """,
                (now_text, now_text, now_text, now_text),
            ).fetchone()

        def age_seconds(timestamp: str | None) -> int:
            if timestamp is None:
                return 0
            occurred_at = datetime.fromisoformat(timestamp)
            if occurred_at.tzinfo is None:
                occurred_at = occurred_at.replace(tzinfo=UTC)
            return max(0, int((now - occurred_at.astimezone(UTC)).total_seconds()))

        return {
            "total": int(row[0] or 0),
            "delivered": int(row[1] or 0),
            "dead_lettered": int(row[2] or 0),
            "pending": int(row[3] or 0),
            "leased": int(row[4] or 0),
            "oldest_pending_age_seconds": age_seconds(row[5]),
            "oldest_dead_letter_age_seconds": age_seconds(row[6]),
            "seconds_since_last_successful_delivery": (
                age_seconds(row[7]) if row[7] is not None else None
            ),
            "retry_ready": int(row[8] or 0),
            "expired_leases": int(row[9] or 0),
        }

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
                self._connection.execute(
                    """
                    INSERT INTO pii_audit_outbox (
                        event_id, occurred_at, payload_json, next_attempt_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        occurred_at,
                        event.model_dump_json(),
                        datetime.now(UTC).isoformat(timespec="microseconds"),
                    ),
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
            # Pending events are retained until delivery or dead-lettering.
            # Retention must never silently discard an alert that has not reached
            # the centralized receiver.
            outbox_cursor = self._connection.execute(
                """
                DELETE FROM pii_audit_outbox
                WHERE occurred_at < ?
                  AND (delivered_at IS NOT NULL OR dead_lettered_at IS NOT NULL)
                """,
                (cutoff,),
            )
            return (
                int(cursor.rowcount)
                + int(pii_cursor.rowcount)
                + int(outbox_cursor.rowcount)
            )

    def close(self) -> None:
        """Close the underlying SQLite connection exactly once."""

        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True
