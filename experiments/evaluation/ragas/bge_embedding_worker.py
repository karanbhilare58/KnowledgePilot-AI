"""Line-oriented worker exposing the project's BGE model to the Ragas process.

This module must run with the project ``.venv``. The Ragas evaluation process
talks to it over stdin/stdout, so the large PyTorch/Sentence Transformers stack
is not duplicated into the separate ``.venv-eval`` environment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from huggingface_hub.constants import HF_HUB_CACHE

from backend.ingestion.embedding.encoder import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
)


def main() -> None:
    model_cache = Path(HF_HUB_CACHE) / "models--BAAI--bge-small-en-v1.5"
    main_ref = model_cache / "refs" / "main"
    if not main_ref.is_file():
        raise FileNotFoundError(
            "The cached BAAI/bge-small-en-v1.5 model ref is missing; "
            "download the model in the project environment before evaluation"
        )
    revision = main_ref.read_text(encoding="utf-8").strip()
    model_snapshot = model_cache / "snapshots" / revision
    if not (model_snapshot / "config.json").is_file():
        raise FileNotFoundError(
            "The cached BAAI/bge-small-en-v1.5 snapshot is incomplete: "
            f"{model_snapshot}"
        )
    encoder = SentenceTransformerEncoder(
        model_name=str(model_snapshot),
        device="cpu",
        batch_size=32,
        query_instruction=DEFAULT_QUERY_INSTRUCTION,
    )
    sys.stdout.write(
        json.dumps(
            {
                "ready": True,
                "model": DEFAULT_EMBEDDING_MODEL,
                "dimension": encoder.dimension,
            }
        )
        + "\n"
    )
    sys.stdout.flush()

    for line in sys.stdin:
        request: Any = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise TypeError("Request must be a JSON object")
            if request.get("operation") == "close":
                sys.stdout.write('{"closed":true}\n')
                sys.stdout.flush()
                return
            texts = request.get("texts")
            if not isinstance(texts, list) or not all(
                isinstance(text, str) and text.strip() for text in texts
            ):
                raise ValueError("texts must be a non-empty list of non-empty strings")
            embeddings = encoder.embed_queries(texts)
            response: dict[str, Any] = {
                "request_id": request.get("request_id"),
                "embeddings": embeddings,
                "dimension": encoder.dimension,
                "model": DEFAULT_EMBEDDING_MODEL,
            }
        except Exception as exc:  # noqa: BLE001 - return typed worker errors to caller
            response = {
                "request_id": request.get("request_id") if isinstance(request, dict) else None,
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            }
        sys.stdout.write(json.dumps(response, allow_nan=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()