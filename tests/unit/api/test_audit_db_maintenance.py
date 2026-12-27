"""Tests for operator-facing audit database maintenance commands."""

from __future__ import annotations

from backend.api.audit import PiiSecurityAuditEvent, SQLiteUploadAuditStore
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