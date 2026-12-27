"""Operator commands for private SQLite audit database backups."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from backend.api.audit import (
    backup_audit_database,
    create_audit_backup_manifest,
    restore_audit_database,
    verify_audit_backup_manifest,
    verify_audit_database,
)


def _print_counts(counts: dict[str, int]) -> None:
    print("Audit database integrity: OK")
    for table, count in counts.items():
        print(f"{table}: {count}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create and verify private audit DB backup files for encrypted storage."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    backup = commands.add_parser("backup", help="create a consistent SQLite backup")
    backup.add_argument("--source", required=True, type=Path)
    backup.add_argument("--destination", required=True, type=Path)
    backup.add_argument(
        "--replace",
        action="store_true",
        help="atomically replace an existing private destination file",
    )

    verify = commands.add_parser("verify", help="check integrity and required schema")
    verify.add_argument("--database", required=True, type=Path)
    verify.add_argument("--manifest", type=Path, help="also verify a backup checksum manifest")
    verify.add_argument("--public-key", type=Path, help="trusted Ed25519 public key for signed manifests")
    verify.add_argument("--key-id", help="expected trusted signing-key identifier")

    manifest = commands.add_parser(
        "manifest", help="create a SHA-256 manifest for a verified audit backup"
    )
    manifest.add_argument("--database", required=True, type=Path)
    manifest.add_argument("--manifest", type=Path, help="manifest destination (default: DATABASE.manifest.json)")
    manifest.add_argument("--replace", action="store_true", help="replace an existing manifest")
    manifest.add_argument("--signing-key", type=Path, help="owner-only Ed25519 private PEM key")
    manifest.add_argument("--key-id", help="stable identifier for the signing key")

    restore = commands.add_parser(
        "restore", help="atomically restore a verified snapshot to an offline database path"
    )
    restore.add_argument("--backup", required=True, type=Path)
    restore.add_argument("--destination", required=True, type=Path)
    restore.add_argument("--manifest", type=Path, help="verify the snapshot manifest before restoring")
    restore.add_argument("--public-key", type=Path, help="trusted Ed25519 public key for signed manifests")
    restore.add_argument("--key-id", help="expected trusted signing-key identifier")
    restore.add_argument(
        "--replace",
        action="store_true",
        help="replace the existing destination database",
    )
    restore.add_argument(
        "--confirm-offline",
        action="store_true",
        help="confirm all API processes and audit forwarders using the destination are stopped",
    )

    redrive = commands.add_parser(
        "redrive", help="requeue dead-lettered PII audit events after fixing the receiver"
    )
    redrive.add_argument("--database", required=True, type=Path)
    target = redrive.add_mutually_exclusive_group(required=True)
    target.add_argument("--event-id", help="redrive exactly one dead-lettered event")
    target.add_argument(
        "--all-dead-lettered",
        action="store_true",
        help="redrive every dead-lettered event in this database",
    )
    redrive.add_argument(
        "--confirm",
        action="store_true",
        help="confirm this operation changes pending delivery state",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "backup":
            destination = backup_audit_database(
                args.source, args.destination, overwrite=args.replace
            )
            print(f"Backup created and verified: {destination}")
            _print_counts(verify_audit_database(destination))
            return 0

        if args.command == "manifest":
            manifest_path = create_audit_backup_manifest(
                args.database,
                args.manifest,
                overwrite=args.replace,
                signing_key_path=args.signing_key,
                key_id=args.key_id,
            )
            print(f"Audit backup manifest created: {manifest_path}")
            if args.signing_key is not None:
                print(f"Manifest signature: Ed25519 (key ID: {args.key_id})")
            return 0

        if args.command == "verify":
            if args.manifest is None and (args.public_key is not None or args.key_id is not None):
                raise ValueError("--public-key and --key-id require --manifest")
            counts = (
                verify_audit_backup_manifest(
                    args.database,
                    args.manifest,
                    verification_key_path=args.public_key,
                    expected_key_id=args.key_id,
                )
                if args.manifest is not None
                else verify_audit_database(args.database)
            )
            if args.manifest is not None:
                print("Audit backup manifest integrity: OK")
                if args.public_key is not None:
                    print("Audit backup manifest signature: OK")
            _print_counts(counts)
            return 0

        if args.command == "restore":
            if not args.confirm_offline:
                print(
                    "Restore refused: stop all API/audit-forwarder processes and pass --confirm-offline.",
                    file=sys.stderr,
                )
                return 2
            if args.manifest is not None:
                verify_audit_backup_manifest(
                    args.backup,
                    args.manifest,
                    verification_key_path=args.public_key,
                    expected_key_id=args.key_id,
                )
            elif args.public_key is not None or args.key_id is not None:
                raise ValueError("--public-key and --key-id require --manifest")
            destination = restore_audit_database(
                args.backup, args.destination, overwrite=args.replace
            )
            print(f"Audit database restored and verified: {destination}")
            _print_counts(verify_audit_database(destination))
            return 0

        if not args.confirm:
            print("Redrive refused: pass --confirm after resolving the receiver issue.", file=sys.stderr)
            return 2

        # Verify first: opening a misspelled SQLite path would otherwise create
        # a new empty database and make a successful no-op look like recovery.
        verify_audit_database(args.database)

        from backend.api.audit import SQLiteUploadAuditStore

        store = SQLiteUploadAuditStore(args.database)
        try:
            count = store.redrive_dead_lettered_pii_audit(
                event_id=args.event_id
            )
        finally:
            store.close()
        print(f"Re-queued {count} dead-lettered PII audit event(s).")
        return 0
    except (FileExistsError, OSError, sqlite3.Error, TypeError, ValueError) as exc:
        print(f"Audit database operation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())