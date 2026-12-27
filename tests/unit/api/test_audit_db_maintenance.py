"""Tests for operator-facing audit database maintenance commands."""

from __future__ import annotations

import json
import stat

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from backend.api import audit as audit_module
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


def _write_ed25519_key_pair(directory):
    key_directory = directory / "signing-keys"
    key_directory.mkdir(mode=0o700, parents=True)
    private_key = Ed25519PrivateKey.generate()
    private_path = key_directory / "audit-signing-private.pem"
    public_path = key_directory / "audit-signing-public.pem"
    private_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    public_path.write_bytes(
        private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    private_path.chmod(0o600)
    public_path.chmod(0o600)
    return private_path, public_path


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


def test_signed_manifest_verifies_with_trusted_ed25519_key(tmp_path):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(50))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    private_key, public_key = _write_ed25519_key_pair(tmp_path)
    manifest = tmp_path / "manifests" / "snapshot.manifest.json"
    manifest.parent.mkdir(mode=0o700)

    create_audit_backup_manifest(
        backup,
        manifest,
        signing_key_path=private_key,
        key_id="audit-prod-2026",
    )

    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    assert manifest_data["signature_algorithm"] == "ed25519"
    assert manifest_data["signature_key_id"] == "audit-prod-2026"
    assert len(manifest_data["signature"]) == 88
    assert verify_audit_backup_manifest(
        backup,
        manifest,
        verification_key_path=public_key,
        expected_key_id="audit-prod-2026",
    ) == {
        "upload_audit_events": 0,
        "pii_security_audit_events": 1,
        "pii_audit_outbox": 1,
    }


def test_signed_manifest_requires_trusted_public_key_and_expected_key_id(tmp_path):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(51))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    private_key, public_key = _write_ed25519_key_pair(tmp_path)
    manifest = create_audit_backup_manifest(
        backup, signing_key_path=private_key, key_id="audit-prod-2026"
    )

    with pytest.raises(ValueError, match="requires a trusted public key"):
        verify_audit_backup_manifest(backup, manifest)
    with pytest.raises(ValueError, match="both a public key and expected key ID"):
        verify_audit_backup_manifest(
            backup, manifest, verification_key_path=public_key
        )
    with pytest.raises(ValueError, match="key ID does not match"):
        verify_audit_backup_manifest(
            backup,
            manifest,
            verification_key_path=public_key,
            expected_key_id="retired-audit-key",
        )


def test_signed_manifest_rejects_wrong_public_key_and_manifest_tampering(tmp_path):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(52))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    private_key, _public_key = _write_ed25519_key_pair(tmp_path / "trusted")
    _wrong_private_key, wrong_public_key = _write_ed25519_key_pair(tmp_path / "wrong")
    manifest = create_audit_backup_manifest(
        backup, signing_key_path=private_key, key_id="audit-prod-2026"
    )

    with pytest.raises(ValueError, match="signature verification failed"):
        verify_audit_backup_manifest(
            backup,
            manifest,
            verification_key_path=wrong_public_key,
            expected_key_id="audit-prod-2026",
        )

    contents = json.loads(manifest.read_text(encoding="utf-8"))
    contents["created_at"] = "2020-01-01T00:00:00Z"
    manifest.write_text(json.dumps(contents), encoding="utf-8")
    manifest.chmod(0o600)
    with pytest.raises(ValueError, match="signature verification failed"):
        verify_audit_backup_manifest(
            backup,
            manifest,
            verification_key_path=_public_key,
            expected_key_id="audit-prod-2026",
        )


def test_manifest_signing_rejects_incomplete_configuration_and_unsafe_key_files(
    tmp_path,
):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    private_key, public_key = _write_ed25519_key_pair(tmp_path)

    with pytest.raises(ValueError, match="both a private key and key ID"):
        create_audit_backup_manifest(backup, key_id="audit-prod-2026")
    with pytest.raises(ValueError, match="invalid format"):
        create_audit_backup_manifest(
            backup, signing_key_path=private_key, key_id="bad key id"
        )

    private_key.chmod(0o644)
    with pytest.raises(ValueError, match="must not grant group or other access"):
        create_audit_backup_manifest(
            backup, signing_key_path=private_key, key_id="audit-prod-2026"
        )
    private_key.chmod(0o600)

    linked_key = private_key.with_name("linked-private.pem")
    linked_key.symlink_to(private_key)
    with pytest.raises(ValueError, match="regular file"):
        create_audit_backup_manifest(
            backup, signing_key_path=linked_key, key_id="audit-prod-2026"
        )

    with pytest.raises(ValueError, match="unsigned"):
        unsigned_manifest = create_audit_backup_manifest(backup)
        verify_audit_backup_manifest(
            backup,
            unsigned_manifest,
            verification_key_path=public_key,
            expected_key_id="audit-prod-2026",
        )


def test_signed_manifest_cli_can_verify_and_restore_with_trusted_key(tmp_path, capsys):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(53))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    private_key, public_key = _write_ed25519_key_pair(tmp_path)
    manifest = tmp_path / "manifests" / "snapshot.manifest.json"
    manifest.parent.mkdir(mode=0o700)

    assert main(
        [
            "manifest",
            "--database",
            str(backup),
            "--manifest",
            str(manifest),
            "--signing-key",
            str(private_key),
            "--key-id",
            "audit-prod-2026",
        ]
    ) == 0
    assert "Manifest signature: Ed25519" in capsys.readouterr().out

    assert main(
        [
            "verify",
            "--database",
            str(backup),
            "--manifest",
            str(manifest),
            "--public-key",
            str(public_key),
            "--key-id",
            "audit-prod-2026",
            "--require-signature",
        ]
    ) == 0
    verify_output = capsys.readouterr().out
    assert "Audit backup manifest integrity: OK" in verify_output
    assert "Audit backup manifest signature: OK" in verify_output

    destination = tmp_path / "restored" / "events.sqlite3"
    assert main(
        [
            "restore",
            "--backup",
            str(backup),
            "--manifest",
            str(manifest),
            "--destination",
            str(destination),
            "--public-key",
            str(public_key),
            "--key-id",
            "audit-prod-2026",
            "--require-signature",
            "--confirm-offline",
        ]
    ) == 0
    restore_output = capsys.readouterr().out
    assert "Audit backup manifest verified against staged restore bytes." in restore_output
    assert "Audit database restored and verified" in restore_output
    assert destination.read_bytes() == backup.read_bytes()


def test_require_signature_rejects_unsigned_manifest_and_missing_trust(
    tmp_path, capsys
):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(54))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    manifest = create_audit_backup_manifest(backup)
    _private_key, public_key = _write_ed25519_key_pair(tmp_path)

    assert main(
        [
            "verify",
            "--database",
            str(backup),
            "--manifest",
            str(manifest),
            "--require-signature",
        ]
    ) == 1
    assert "requires a trusted public key" in capsys.readouterr().err

    assert main(
        [
            "verify",
            "--database",
            str(backup),
            "--manifest",
            str(manifest),
            "--public-key",
            str(public_key),
            "--key-id",
            "audit-prod-2026",
            "--require-signature",
        ]
    ) == 1
    verification_error = capsys.readouterr().err
    assert "signature is required" in verification_error

    destination = tmp_path / "restored" / "events.sqlite3"
    destination_store = SQLiteUploadAuditStore(destination)
    original_event = _event(55)
    destination_store.append_pii_alert(original_event)
    destination_store.close()
    destination_before = destination.read_bytes()

    assert main(
        [
            "restore",
            "--backup",
            str(backup),
            "--manifest",
            str(manifest),
            "--destination",
            str(destination),
            "--public-key",
            str(public_key),
            "--key-id",
            "audit-prod-2026",
            "--require-signature",
            "--replace",
            "--confirm-offline",
        ]
    ) == 1
    restore_error = capsys.readouterr().err
    assert "signature is required" in restore_error
    assert destination.read_bytes() == destination_before


def test_checksum_only_manifest_restore_remains_supported_without_policy_flag(
    tmp_path, capsys
):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(56))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    manifest = create_audit_backup_manifest(backup)
    destination = tmp_path / "restored" / "events.sqlite3"

    assert main(
        [
            "restore",
            "--backup",
            str(backup),
            "--manifest",
            str(manifest),
            "--destination",
            str(destination),
            "--confirm-offline",
        ]
    ) == 0
    assert "manifest verified against staged restore bytes" in capsys.readouterr().out
    assert destination.read_bytes() == backup.read_bytes()


def test_require_signature_needs_manifest_and_trusted_key(tmp_path, capsys):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()

    assert main(
        ["verify", "--database", str(backup), "--require-signature"]
    ) == 1
    assert "--require-signature requires --manifest" in capsys.readouterr().err

    manifest = create_audit_backup_manifest(backup)
    assert main(
        [
            "restore",
            "--backup",
            str(backup),
            "--manifest",
            str(manifest),
            "--destination",
            str(tmp_path / "restored" / "events.sqlite3"),
            "--require-signature",
            "--confirm-offline",
        ]
    ) == 1
    assert "requires a trusted public key" in capsys.readouterr().err


def test_trusted_keyring_verifies_rotated_keys_and_restores_older_manifests(
    tmp_path, capsys
):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    source_store.append_pii_alert(_event(60))
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()

    previous_private, previous_public = _write_ed25519_key_pair(tmp_path / "previous")
    current_private, current_public = _write_ed25519_key_pair(tmp_path / "current")
    previous_manifest = tmp_path / "manifests" / "previous.json"
    current_manifest = tmp_path / "manifests" / "current.json"
    previous_manifest.parent.mkdir(mode=0o700)
    create_audit_backup_manifest(
        backup,
        previous_manifest,
        signing_key_path=previous_private,
        key_id="audit-prod-2025",
    )
    create_audit_backup_manifest(
        backup,
        current_manifest,
        signing_key_path=current_private,
        key_id="audit-prod-2026",
    )

    trusted_directory = tmp_path / "trusted-keys"
    trusted_directory.mkdir(mode=0o700)
    for key_id, public_key in (
        ("audit-prod-2025", previous_public),
        ("audit-prod-2026", current_public),
    ):
        trusted_file = trusted_directory / f"{key_id}.pub.pem"
        trusted_file.write_bytes(public_key.read_bytes())
        trusted_file.chmod(0o600)

    for manifest, key_id in (
        (previous_manifest, "audit-prod-2025"),
        (current_manifest, "audit-prod-2026"),
    ):
        assert main(
            [
                "verify",
                "--database",
                str(backup),
                "--manifest",
                str(manifest),
                "--trusted-key-dir",
                str(trusted_directory),
                "--key-id",
                key_id,
                "--require-signature",
            ]
        ) == 0
        assert "signature: OK" in capsys.readouterr().out

    restored = tmp_path / "restored" / "events.sqlite3"
    assert main(
        [
            "restore",
            "--backup",
            str(backup),
            "--manifest",
            str(previous_manifest),
            "--destination",
            str(restored),
            "--trusted-key-dir",
            str(trusted_directory),
            "--key-id",
            "audit-prod-2025",
            "--require-signature",
            "--confirm-offline",
        ]
    ) == 0
    assert "restored and verified" in capsys.readouterr().out


def test_trusted_keyring_rejects_revoked_keys_invalid_ids_and_unsafe_directory(
    tmp_path, capsys
):
    source_database = tmp_path / "source" / "events.sqlite3"
    source_store = SQLiteUploadAuditStore(source_database)
    backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(source_database, backup)
    source_store.close()
    private_key, public_key = _write_ed25519_key_pair(tmp_path)
    manifest = create_audit_backup_manifest(
        backup,
        signing_key_path=private_key,
        key_id="audit-prod-2026",
    )

    trusted_directory = tmp_path / "trusted-keys"
    trusted_directory.mkdir(mode=0o700)
    trusted_file = trusted_directory / "audit-prod-2026.pub.pem"
    trusted_file.write_bytes(public_key.read_bytes())
    trusted_file.chmod(0o600)

    arguments = [
        "verify",
        "--database",
        str(backup),
        "--manifest",
        str(manifest),
        "--trusted-key-dir",
        str(trusted_directory),
        "--key-id",
        "audit-prod-2026",
    ]

    trusted_directory.chmod(0o755)
    assert main(arguments) == 1
    assert "must not grant group or other access" in capsys.readouterr().err
    trusted_directory.chmod(0o700)

    trusted_file.unlink()
    assert main(arguments) == 1
    assert "No such file or directory" in capsys.readouterr().err

    traversal_arguments = arguments.copy()
    traversal_arguments[-1] = "../audit-prod-2026"
    assert main(traversal_arguments) == 1
    assert "valid --key-id" in capsys.readouterr().err

    trusted_file.symlink_to(public_key)
    assert main(arguments) == 1
    assert "must not be a symlink" in capsys.readouterr().err


def test_restore_rejects_source_replacement_after_precheck_and_preserves_destination(
    tmp_path, monkeypatch
):
    original_source = tmp_path / "original-source" / "events.sqlite3"
    original_store = SQLiteUploadAuditStore(original_source)
    original_store.append_pii_alert(_event(70))
    original_backup = tmp_path / "backups" / "snapshot.sqlite3"
    backup_audit_database(original_source, original_backup)
    original_store.close()

    altered_source = tmp_path / "altered-source" / "events.sqlite3"
    altered_store = SQLiteUploadAuditStore(altered_source)
    altered_store.append_pii_alert(_event(71))
    altered_backup = tmp_path / "altered-backups" / "snapshot.sqlite3"
    backup_audit_database(altered_source, altered_backup)
    altered_store.close()

    private_key, public_key = _write_ed25519_key_pair(tmp_path)
    manifest = create_audit_backup_manifest(
        original_backup,
        signing_key_path=private_key,
        key_id="audit-prod-2026",
    )

    destination = tmp_path / "destination" / "events.sqlite3"
    destination_store = SQLiteUploadAuditStore(destination)
    destination_event = _event(72)
    destination_store.append_pii_alert(destination_event)
    destination_store.close()
    destination_before = destination.read_bytes()

    original_mkdtemp = audit_module.tempfile.mkdtemp

    def replace_source_before_staging(*args, **kwargs):
        # This runs after the source's initial SQLite precheck but before the
        # restore code opens the backup descriptor for its private staging copy.
        original_backup.write_bytes(altered_backup.read_bytes())
        original_backup.chmod(0o600)
        return original_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(
        audit_module.tempfile, "mkdtemp", replace_source_before_staging
    )

    with pytest.raises(ValueError, match="does not match its integrity manifest"):
        restore_audit_database(
            original_backup,
            destination,
            overwrite=True,
            manifest_path=manifest,
            verification_key_path=public_key,
            expected_key_id="audit-prod-2026",
        )

    assert destination.read_bytes() == destination_before
    restored_store = SQLiteUploadAuditStore(destination)
    assert restored_store._connection.execute(
        "SELECT event_id FROM pii_audit_outbox"
    ).fetchone()[0] == destination_event.event_id
    restored_store.close()
