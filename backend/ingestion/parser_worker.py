"""Resource-limited subprocess entry point for untrusted document parsing.

Keep this module's imports lightweight: resource limits must be applied before
loading PyMuPDF, python-docx, BeautifulSoup, or the format-loader modules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _set_limit(resource_module: Any, resource_name: str, requested: int) -> None:
    resource_id = getattr(resource_module, resource_name)
    _, hard_limit = resource_module.getrlimit(resource_id)
    value = requested if hard_limit == resource_module.RLIM_INFINITY else min(
        requested, hard_limit
    )
    resource_module.setrlimit(resource_id, (value, value))


def _apply_resource_limits(memory_bytes: int, cpu_seconds: int, output_bytes: int) -> None:
    try:
        import resource
    except ImportError as exc:  # pragma: no cover - deployment is Linux
        raise RuntimeError("Resource-limited parsing requires a Unix worker") from exc

    _set_limit(resource, "RLIMIT_AS", memory_bytes)
    _set_limit(resource, "RLIMIT_CPU", cpu_seconds)
    _set_limit(resource, "RLIMIT_FSIZE", output_bytes)
    _set_limit(resource, "RLIMIT_NOFILE", 32)
    _set_limit(resource, "RLIMIT_NPROC", 16)
    _set_limit(resource, "RLIMIT_CORE", 0)


def _document_payload(document: Any) -> dict[str, Any]:
    payload = document.model_dump(mode="json")
    metadata = payload.get("metadata", {})
    if isinstance(metadata, dict):
        metadata.pop("source", None)
        title = metadata.get("title")
        if isinstance(title, str):
            metadata["title"] = title[:1_000]
    return payload


def _parse(args: argparse.Namespace) -> int:
    _apply_resource_limits(
        memory_bytes=args.memory_mb * 1024 * 1024,
        cpu_seconds=args.cpu_seconds,
        output_bytes=args.max_output_bytes,
    )

    # Imports with native parsers happen only after resource limits are active.
    import pymupdf

    from backend.ingestion.pipeline import ingest_document

    source_path = Path(args.source)
    if source_path.suffix.casefold() == ".pdf":
        try:
            with pymupdf.open(source_path) as pdf:
                if len(pdf) > args.max_pages:
                    return 2
        except (pymupdf.FileDataError, RuntimeError):
            return 1

    try:
        documents = ingest_document(str(source_path))
        extracted_characters = sum(len(document.content) for document in documents)
        if extracted_characters > args.max_characters:
            return 3

        result = json.dumps(
            [_document_payload(document) for document in documents],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(result) > args.max_output_bytes:
            return 4
        Path(args.output).write_bytes(result)
        return 0
    except Exception:  # noqa: BLE001 - isolate parser/native-library failures
        # Do not return parser exception details or document text to the API log.
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-pages", type=int, required=True)
    parser.add_argument("--max-characters", type=int, required=True)
    parser.add_argument("--memory-mb", type=int, required=True)
    parser.add_argument("--cpu-seconds", type=int, required=True)
    parser.add_argument("--max-output-bytes", type=int, required=True)
    args = parser.parse_args()
    return _parse(args)


if __name__ == "__main__":
    sys.exit(main())