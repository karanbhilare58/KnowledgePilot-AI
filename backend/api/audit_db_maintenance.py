"""Operator commands for private SQLite audit database backups."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from backend.api.audit import backup_audit_database, verify_audit_database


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

        _print_counts(verify_audit_database(args.database))
        return 0
    except (FileExistsError, OSError, sqlite3.Error, ValueError) as exc:
        print(f"Audit database operation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())