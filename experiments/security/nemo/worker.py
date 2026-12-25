"""Persistent, metadata-only NeMo Guardrails IORails JSONL worker."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "experiments" / "security" / "nemo"
MAX_INPUT_CHARACTERS = 100_000


def _write(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=True, allow_nan=False) + "\n")
    sys.stdout.flush()


async def _serve() -> None:
    # Do not enable content capture/telemetry in the security sidecar. The
    # process receives untrusted user and document text but emits metadata only.
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    logging.getLogger("nemoguardrails").setLevel(logging.WARNING)
    config = RailsConfig.from_path(str(CONFIG_PATH))
    rails = Guardrails(config, use_iorails=True, require_iorails=True)
    _write({"ready": True, "engine": "IORails", "version": "0.25.0"})
    try:
        for line in sys.stdin:
            request: Any = None
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise TypeError("Request must be a JSON object")
                if request.get("operation") == "close":
                    _write({"closed": True})
                    return
                request_id = request.get("request_id")
                surface = request.get("surface")
                content = request.get("content")
                if surface not in {"input", "output"}:
                    raise ValueError("Unsupported NeMo rail direction")
                if (
                    not isinstance(content, str)
                    or not content.strip()
                    or len(content) > MAX_INPUT_CHARACTERS
                ):
                    raise ValueError("content must be non-empty and within the size limit")
                role = "user" if surface == "input" else "assistant"
                result = await rails.check_async([{"role": role, "content": content}])
                status = getattr(result.status, "value", str(result.status)).casefold()
                if result.status == RailStatus.BLOCKED or status == "blocked":
                    rail = result.rail if isinstance(result.rail, str) else "unknown"
                    _write(
                        {
                            "request_id": request_id,
                            "status": "blocked",
                            "rail": rail[:100],
                        }
                    )
                elif status in {"passed", "pass"}:
                    _write({"request_id": request_id, "status": "passed", "rail": None})
                else:
                    raise RuntimeError("NeMo returned an unknown rail status")
            except Exception as exc:  # noqa: BLE001 - never echo content or exception text
                _write(
                    {
                        "request_id": request.get("request_id")
                        if isinstance(request, dict)
                        else None,
                        "error_type": type(exc).__name__,
                        "error": "NeMo security check failed; content was not logged",
                    }
                )
    finally:
        await rails.shutdown()


def main() -> None:
    asyncio.run(_serve())


if __name__ == "__main__":
    main()