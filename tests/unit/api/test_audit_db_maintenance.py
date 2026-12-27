"""Tests for operator-facing audit database maintenance commands."""

from __future__ import annotations

import stat

import pytest

from backend.api.audit import (
    PiiSecurityAuditEvent,
    SQLiteUploadAuditStore,
    backup_audit_database,
    create_audit_backup_manifest,
    restore_audit_database,
    verify_audit_backup_manifest,
)
from backend.api.audit_db_maintenance import main


def _dead_letter(store: SQLiteUploadAuditStore, event: PiiSecurityAuditEvent) -> None:
    store.append_pii_alert(event)
    claimed = store.claim_pii_audit_batch(limit=1, lease_seconds=60)
    assert [item.event_id for item in claimed] == [event.event_id]
    assert store.mark_pii_audit_delivery_failed(
        event.event_id, error_type="PiiAuditPermanentDeliveryError", max_attempts=1
    )


def _event(number: int) -> PiiSecurityAuditEvent:
    return PiiSecurityAuditEvent(
        request_id=f"request-redrive-{number}",
        tenant_id="tenant-redrive",
        owner_id="owner-redrive",
        surface="generated_output",
        resource_type="conversation_turn",
        resource_id=f"conversation-redrive-{number}",
        alert_count=1,
        entity_count=1,
        entity_types=["EMAIL_ADDRESS"],
    )


def test_redrive_command_requires_confirmation_and_supports_single_and_all(
    tmp_path, capsys
):
    database = tmp_path / "audit" / "events.sqlite3"
    store = SQLiteUploadAuditStore(database)
    events = [_event(1), _event(2)]
    for event in events:
        _dead_letter(store, event)
    store.close()

    assert (
        main(
            [
                "redrive",
                "--database",
                str(database),
                "--event-id",
                events[0].event_id,
            ]
        )
        == 2
    )
    assert "Redrive refused" in capsys.readouterr().err

    assert (
        main(
            [
                "redrive",
                "--database",
                str(database),
                "--event-id",
                events[0].event_id,
                "--confirm",
            ]
        )
        == 0
    )
    store = SQLiteUploadAuditStore(database)
    assert store.pii_audit_delivery_stats()["pending"] == 1
    assert store.pii_audit_delivery_stats()["dead_lettered"] == 1
    stored_payload = store._connection.execute(
        "SELECT payload_json FROM pii_audit_outbox WHERE event_id = ?",
        (events[0].event_id,),
    ).fetchone()[0]
    store.close()

    assert (
        main(
            [
                "redrive",
                "--database",
                str(database),
                "--all-dead-lettered",
                "--confirm",
            ]
        )
        == 0
    )
    store = SQLiteUploadAuditStore(database)
    assert store.pii_audit_delivery_stats()["pending"] == 2
    assert store.pii_audit_delivery_stats()["dead_lettered"] == 0
    assert store._connection.execute(
        "SELECT payload_json FROM pii_audit_outbox WHERE event_id = ?",
        (events[0].event_id,),
    ).fetchone()[0] == stored_payload
    store.close()


def test_redrive_command_does_not_create_database_for_a_missing_path(tmp_path, capsys):
    missing_database = tmp_path / "missing" / "misspelled.sqlite3"
    missing_database.parent.mkdir(mode=0o700)

    result = main(
        [
            "redrive",
            "--database",
            str(missing_database),
            "--all-dead-lettered",
            "--confirm",
        ]
    )

    assert result == 1
    assert not missing_database.exists()
    assert "Audit database does not exist" in capsys.readouterr().err


def test_restore_cli_requires_offline_confirmation_and_explicit_replace(
    tmp_path, capsys
):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_event = _event(10)
    source_store.append_pii_alert(source_event)
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    manifest = create_audit_backup_manifest(backup)

    destination = tmp_path / "destination" / "events.sqlite3"
    destination_store = SQLiteUploadAuditStore(destination)
    old_event = _event(11)
    destination_store.append_pii_alert(old_event)
    destination_store.close()

    common = [
        "restore",
        "--backup",
        str(backup),
        "--manifest",
        str(manifest),
        "--destination",
        str(destination),
    ]
    assert main([*common, "--replace"]) == 2
    assert "--confirm-offline" in capsys.readouterr().err

    assert main([*common, "--confirm-offline"]) == 1
    assert "already exists" in capsys.readouterr().err

    destination_store = SQLiteUploadAuditStore(destination)
    assert destination_store.pii_audit_delivery_stats()["total"] == 1
    assert destination_store._connection.execute(
        "SELECT event_id FROM pii_audit_outbox"
    ).fetchone()[0] == old_event.event_id
    destination_store.close()

    assert main([*common, "--confirm-offline", "--replace"]) == 0
    output = capsys.readouterr().out
    assert "Audit database restored and verified" in output
    assert "pii_audit_outbox: 1" in output

    destination_store = SQLiteUploadAuditStore(destination)
    assert destination_store.pii_audit_delivery_stats()["total"] == 1
    restored_row = destination_store._connection.execute(
        "SELECT event_id FROM pii_audit_outbox"
    ).fetchone()
    assert restored_row == (source_event.event_id,)
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert stat.S_IMODE(destination.parent.stat().st_mode) == 0o700
    destination_store.close()


def test_restore_rejects_destination_with_sqlite_sidecars(tmp_path):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(20))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()

    destination = tmp_path / "destination" / "events.sqlite3"
    destination_store = SQLiteUploadAuditStore(destination)
    destination_store.close()
    wal_sidecar = destination.with_name(f"{destination.name}-wal")
    wal_sidecar.write_bytes(b"stale sidecar")

    with pytest.raises(ValueError, match="SQLite sidecar files"):
        restore_audit_database(backup, destination, overwrite=True)

    destination_store = SQLiteUploadAuditStore(destination)
    assert destination_store.pii_audit_delivery_stats()["total"] == 0
    destination_store.close()


def test_restore_rejects_invalid_backup_before_creating_destination(tmp_path):
    backup = tmp_path / "backups" / "not-a-database.sqlite3"
    backup.parent.mkdir(mode=0o700)
    backup.write_bytes(b"invalid backup")
    backup.chmod(0o600)
    destination = tmp_path / "restored" / "events.sqlite3"

    with pytest.raises(ValueError, match="unreadable|integrity"):
        restore_audit_database(backup, destination)

    assert not destination.parent.exists()
    assert not destination.exists()


def test_manifest_cli_creates_private_checksum_and_verify_reports_table_counts(
    tmp_path, capsys
):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(30))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()

    manifest_path = tmp_path / "manifests" / f"{backup.name}.manifest.json"
    manifest_path.parent.mkdir(mode=0o700)
    manifest_args = ["manifest", "--database", str(backup), "--manifest", str(manifest_path)]
    assert main(manifest_args) == 0
    assert manifest_path.exists()
    assert stat.S_IMODE(manifest_path.stat().st_mode) == 0o600
    manifest_contents = manifest_path.read_text(encoding="utf-8")
    assert "sha256" in manifest_contents
    assert "size_bytes" in manifest_contents
    assert "table_counts" in manifest_contents
    assert "tenant_id" not in manifest_contents
    assert "request_id" not in manifest_contents

    assert main(manifest_args) == 1
    assert "already exists" in capsys.readouterr().err
    assert main([*manifest_args, "--replace"]) == 0
    capsys.readouterr()

    assert main(["verify", "--database", str(backup), "--manifest", str(manifest_path)]) == 0
    output = capsys.readouterr().out
    assert "Audit backup manifest integrity: OK" in output
    assert "pii_audit_outbox: 1" in output
    assert verify_audit_backup_manifest(backup, manifest_path)["pii_audit_outbox"] == 1


def test_manifest_detects_backup_mismatch_after_database_changes(tmp_path):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(31))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    manifest = create_audit_backup_manifest(backup)

    changed_store = SQLiteUploadAuditStore(backup)
    changed_store.append_pii_alert(_event(32))
    changed_store.close()

    with pytest.raises(ValueError, match="does not match its integrity manifest"):
        verify_audit_backup_manifest(backup, manifest)


def test_restore_with_manifest_rejects_mismatch_before_replacing_destination(
    tmp_path, capsys
):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(40))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    manifest = create_audit_backup_manifest(backup)

    changed_store = SQLiteUploadAuditStore(backup)
    changed_store.append_pii_alert(_event(41))
    changed_store.close()

    destination = tmp_path / "destination" / "events.sqlite3"
    destination_store = SQLiteUploadAuditStore(destination)
    original_event = _event(42)
    destination_store.append_pii_alert(original_event)
    destination_store.close()

    result = main(
        [
            "restore",
            "--backup",
            str(backup),
            "--manifest",
            str(manifest),
            "--destination",
            str(destination),
            "--replace",
            "--confirm-offline",
        ]
    )

    assert result == 1
    assert "does not match its integrity manifest" in capsys.readouterr().err
    destination_store = SQLiteUploadAuditStore(destination)
    assert destination_store._connection.execute(
        "SELECT event_id FROM pii_audit_outbox"
    ).fetchone() == (original_event.event_id,)
    destination_store.close()
