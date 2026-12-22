import os
import stat
from datetime import UTC, datetime, timedelta

import pytest

from backend.api.audit import SQLiteUploadAuditStore, UploadAuditEvent


def build_event(*, occurred_at=None):
    return UploadAuditEvent(
        event_type="upload_attempted",
        request_id="request-1",
        tenant_id="tenant-1",
        owner_id="owner-1",
        occurred_at=occurred_at or datetime.now(UTC),
    )


def test_audit_store_creates_private_directory_and_database_file(tmp_path):
    database = tmp_path / "audit" / "events.sqlite3"
    store = SQLiteUploadAuditStore(database)

    assert stat.S_IMODE(database.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(database.stat().st_mode) == 0o600

    store.append(build_event())
    row = store._connection.execute(
        "SELECT event_type, request_id, tenant_id, owner_id "
        "FROM upload_audit_events"
    ).fetchone()
    assert row == ("upload_attempted", "request-1", "tenant-1", "owner-1")
    columns = {
        item[1]
        for item in store._connection.execute("PRAGMA table_info(upload_audit_events)")
    }
    assert "document_content" not in columns
    assert "access_token" not in columns
    store.close()


def test_audit_store_applies_configured_retention(tmp_path):
    store = SQLiteUploadAuditStore(
        tmp_path / "audit" / "events.sqlite3", retention_days=30
    )
    store.append(
        build_event(occurred_at=datetime.now(UTC) - timedelta(days=31))
    )
    store.append(build_event())

    assert store.cleanup_expired() == 1
    assert store._connection.execute(
        "SELECT COUNT(*) FROM upload_audit_events"
    ).fetchone()[0] == 1
    store.close()


def test_audit_store_rejects_group_or_world_readable_existing_database(tmp_path):
    directory = tmp_path / "audit"
    directory.mkdir(mode=0o700)
    database = directory / "events.sqlite3"
    database.touch(mode=0o644)
    os.chmod(database, 0o644)

    with pytest.raises(ValueError, match="must not grant group or other access"):
        SQLiteUploadAuditStore(database)


def test_audit_store_rejects_symlink_database_path(tmp_path):
    directory = tmp_path / "audit"
    directory.mkdir(mode=0o700)
    target = directory / "target.sqlite3"
    target.touch(mode=0o600)
    link = directory / "events.sqlite3"
    link.symlink_to(target)

    with pytest.raises(ValueError, match="regular file"):
        SQLiteUploadAuditStore(link)


def test_audit_store_rejects_non_positive_retention(tmp_path):
    with pytest.raises(ValueError, match="retention_days must be positive"):
        SQLiteUploadAuditStore(tmp_path / "audit.sqlite3", retention_days=0)


def test_closed_audit_store_rejects_new_events(tmp_path):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    store.close()

    with pytest.raises(RuntimeError, match="closed"):
        store.append(build_event())