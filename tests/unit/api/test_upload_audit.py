import os
import sqlite3
import stat
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException

from backend.api.app import _append_pii_alert_events
from backend.api.audit import (
    PiiSecurityAuditEvent,
    SQLiteUploadAuditStore,
    UploadAuditEvent,
    backup_audit_database,
    verify_audit_database,
)
from backend.api.security import AuthenticatedPrincipal
from backend.security.prompt_injection import PromptSecurityReport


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


def test_audit_database_backup_is_consistent_private_and_verifiable(tmp_path):
    source = tmp_path / "audit" / "events.sqlite3"
    store = SQLiteUploadAuditStore(source)
    store.append(build_event())
    delivered = PiiSecurityAuditEvent(
        request_id="request-pii-delivered",
        tenant_id="tenant-1",
        owner_id="owner-1",
        surface="user_input",
        resource_type="conversation_turn",
        resource_id="conversation-1",
        alert_count=1,
        entity_count=1,
        entity_types=["EMAIL_ADDRESS"],
    ).model_copy(update={"occurred_at": datetime.now(UTC) - timedelta(seconds=5)})
    pending = PiiSecurityAuditEvent(
        request_id="request-pii-pending",
        tenant_id="tenant-1",
        owner_id="owner-1",
        surface="user_input",
        resource_type="conversation_turn",
        resource_id="conversation-2",
        alert_count=1,
        entity_count=1,
        entity_types=["EMAIL_ADDRESS"],
    )
    store.append_pii_alert(delivered)
    store.append_pii_alert(pending)
    claimed = store.claim_pii_audit_batch(limit=1, lease_seconds=120)
    assert [event.event_id for event in claimed] == [delivered.event_id]
    store.mark_pii_audit_delivered(delivered.event_id)

    destination = tmp_path / "backups" / "audit-snapshot.sqlite3"
    result = backup_audit_database(source, destination)

    assert result == destination
    assert stat.S_IMODE(destination.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert verify_audit_database(destination) == {
        "upload_audit_events": 1,
        "pii_security_audit_events": 2,
        "pii_audit_outbox": 2,
    }
    uri = f"{destination.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as backup_connection:
        outbox_rows = backup_connection.execute(
            "SELECT event_id, delivered_at IS NOT NULL, attempts "
            "FROM pii_audit_outbox ORDER BY event_id"
        ).fetchall()
        assert len(outbox_rows) == 2
        assert sum(bool(row[1]) for row in outbox_rows) == 1
        assert sum(row[2] for row in outbox_rows) == 1
    store.close()


def test_audit_backup_refuses_to_replace_existing_file_without_opt_in(tmp_path):
    source = tmp_path / "audit" / "events.sqlite3"
    store = SQLiteUploadAuditStore(source)
    destination = tmp_path / "backups" / "known-good.sqlite3"
    destination.parent.mkdir(mode=0o700)
    destination.write_bytes(b"known-good-backup")
    os.chmod(destination, 0o600)

    with pytest.raises(FileExistsError, match="already exists"):
        backup_audit_database(source, destination)
    assert destination.read_bytes() == b"known-good-backup"

    backup_audit_database(source, destination, overwrite=True)
    assert verify_audit_database(destination) == {
        "upload_audit_events": 0,
        "pii_security_audit_events": 0,
        "pii_audit_outbox": 0,
    }
    store.close()


def test_audit_backup_and_verifier_reject_symlinks_and_corrupt_databases(tmp_path):
    source = tmp_path / "audit" / "events.sqlite3"
    store = SQLiteUploadAuditStore(source)
    backup_directory = tmp_path / "backups"
    backup_directory.mkdir(mode=0o700)
    target = backup_directory / "target.sqlite3"
    target.touch(mode=0o600)
    symlink = backup_directory / "linked.sqlite3"
    symlink.symlink_to(target)

    with pytest.raises(ValueError, match="regular file"):
        backup_audit_database(source, symlink)

    corrupt = backup_directory / "corrupt.sqlite3"
    corrupt.write_bytes(b"not a SQLite database")
    os.chmod(corrupt, 0o600)
    with pytest.raises(ValueError, match="unreadable|integrity"):
        verify_audit_database(corrupt)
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


def test_pii_alert_audit_persists_only_privacy_safe_metadata(tmp_path):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    event = PiiSecurityAuditEvent(
        request_id="request-pii-1",
        tenant_id="tenant-1",
        owner_id="owner-1",
        surface="document_ingestion",
        resource_type="document",
        resource_id="doc-1",
        alert_count=2,
        entity_count=3,
        entity_types=["EMAIL_ADDRESS", "PHONE_NUMBER", "EMAIL_ADDRESS"],
    )

    store.append_pii_alert(event)

    row = store._connection.execute(
        "SELECT request_id, tenant_id, owner_id, surface, resource_type, "
        "resource_id, alert_count, entity_count, entity_types_json "
        "FROM pii_security_audit_events"
    ).fetchone()
    assert row == (
        "request-pii-1",
        "tenant-1",
        "owner-1",
        "document_ingestion",
        "document",
        "doc-1",
        2,
        3,
        '["EMAIL_ADDRESS","PHONE_NUMBER"]',
    )
    columns = {
        item[1]
        for item in store._connection.execute(
            "PRAGMA table_info(pii_security_audit_events)"
        )
    }
    assert "matched_value" not in columns
    assert "source_text" not in columns
    assert "contact@example.com" not in str(row)
    store.close()


def test_pii_alert_audit_rejects_non_category_entity_types():
    with pytest.raises(ValueError, match="uppercase category identifiers"):
        PiiSecurityAuditEvent(
            request_id="request-pii-1",
            tenant_id="tenant-1",
            owner_id="owner-1",
            surface="user_input",
            resource_type="conversation_turn",
            resource_id="conversation-1",
            alert_count=1,
            entity_count=1,
            entity_types=["person: Manoj"],
        )


def test_generation_pii_alerts_are_grouped_and_written_without_source_text(tmp_path):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    principal = AuthenticatedPrincipal(
        subject="owner-1",
        tenant_id="tenant-1",
        scopes=frozenset({"conversations:write"}),
    )
    reports = [
        PromptSecurityReport(
            surface="user_input",
            blocked=False,
            finding_codes=["pii_detected_alert"],
            pii_alert=True,
            pii_entity_count=1,
            pii_entity_types=["EMAIL_ADDRESS"],
        ),
        PromptSecurityReport(
            surface="user_input",
            blocked=False,
            finding_codes=["pii_detected_alert"],
            pii_alert=True,
            pii_entity_count=2,
            pii_entity_types=["PHONE_NUMBER"],
        ),
    ]

    _append_pii_alert_events(
        audit_store=store,
        request_id="request-generation-1",
        principal=principal,
        reports=reports,
        resource_type="conversation_turn",
        resource_id="conversation-1",
    )

    row = store._connection.execute(
        "SELECT request_id, tenant_id, owner_id, surface, resource_type, "
        "resource_id, alert_count, entity_count, entity_types_json "
        "FROM pii_security_audit_events"
    ).fetchone()
    assert row == (
        "request-generation-1",
        "tenant-1",
        "owner-1",
        "user_input",
        "conversation_turn",
        "conversation-1",
        2,
        3,
        '["EMAIL_ADDRESS","PHONE_NUMBER"]',
    )
    store.close()


def test_generation_pii_alerts_fail_closed_without_audit_store():
    principal = AuthenticatedPrincipal(
        subject="owner-1",
        tenant_id="tenant-1",
        scopes=frozenset({"conversations:write"}),
    )
    reports = [
        PromptSecurityReport(
            surface="generated_output",
            blocked=False,
            finding_codes=["pii_detected_alert"],
            pii_alert=True,
            pii_entity_count=1,
            pii_entity_types=["EMAIL_ADDRESS"],
        )
    ]

    with pytest.raises(HTTPException) as error:
        _append_pii_alert_events(
            audit_store=None,
            request_id="request-generation-2",
            principal=principal,
            reports=reports,
            resource_type="conversation_turn",
            resource_id="conversation-2",
        )

    assert error.value.status_code == 503