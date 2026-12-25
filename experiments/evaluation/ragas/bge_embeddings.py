"""Ragas embedding adapter backed by KnowledgePilot's existing BGE encoder."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from ragas.embeddings.base import BaseRagasEmbedding

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class ProjectBgeEmbeddings(BaseRagasEmbedding):
    """Use a persistent ``.venv`` worker rather than duplicating Torch in Ragas.

    BGE query instruction, normalization, tokenizer limits, and model weights
    are identical to the production project's search-query encoder.
    """

    def __init__(
        self,
        *,
        project_root: Path = ROOT,
        startup_timeout_seconds: float = 120.0,
        request_timeout_seconds: float = 60.0,
    ) -> None:
        super().__init__()
        self.project_root = project_root.resolve()
        self.model = DEFAULT_MODEL
        self.startup_timeout_seconds = startup_timeout_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self._lock = threading.Lock()
        self._request_id = 0
        self._closed = False
        python = self.project_root / ".venv" / "bin" / "python"
        if not python.is_file():
            raise FileNotFoundError(
                f"Project Python environment not found: {python}; install the project dependencies first"
            )
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        self._process = subprocess.Popen(
            [str(python), "-m", "experiments.evaluation.ragas.bge_embedding_worker"],
            cwd=self.project_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        try:
            ready = self._read_response(self.startup_timeout_seconds)
            if ready.get("ready") is not True or ready.get("model") != self.model:
                raise RuntimeError("BGE worker returned an invalid startup handshake")
            self.dimension = int(ready["dimension"])
        except Exception:
            self.close()
            raise

    def _read_response(self, timeout_seconds: float) -> dict[str, Any]:
        if self._process.stdout is None:
            raise RuntimeError("BGE worker stdout is unavailable")

        result: list[str] = []
        finished = threading.Event()

        def read_line() -> None:
            try:
                result.append(self._process.stdout.readline())
            finally:
                finished.set()

        reader = threading.Thread(target=read_line, daemon=True)
        reader.start()
        if not finished.wait(timeout_seconds):
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=3)
            raise TimeoutError("Timed out waiting for the BGE embedding worker")
        if not result or not result[0]:
            return_code = self._process.poll()
            raise RuntimeError(
                f"BGE embedding worker exited without a response (exit={return_code})"
            )
        try:
            payload = json.loads(result[0])
        except json.JSONDecodeError as exc:
            raise RuntimeError("BGE worker emitted invalid JSON") from exc
        if not isinstance(payload, dict):
            raise TypeError("BGE worker response must be a JSON object")
        if "error_type" in payload:
            raise RuntimeError(
                f"BGE worker {payload['error_type']}: {payload.get('error', '')}"
            )
        return payload

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._closed or self._process.poll() is not None:
            raise RuntimeError("BGE embedding worker is closed")
        if not texts:
            return []
        if self._process.stdin is None:
            raise RuntimeError("BGE worker stdin is unavailable")
        with self._lock:
            self._request_id += 1
            request_id = self._request_id
            request = {"request_id": request_id, "texts": texts}
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
            response = self._read_response(self.request_timeout_seconds)
            if response.get("request_id") != request_id:
                raise RuntimeError("BGE worker response ID does not match request")
            vectors = response.get("embeddings")
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise RuntimeError("BGE worker returned an invalid embedding batch")
            for vector in vectors:
                if (
                    not isinstance(vector, list)
                    or len(vector) != self.dimension
                    or not all(isinstance(value, (int, float)) for value in vector)
                ):
                    raise RuntimeError("BGE worker returned a malformed embedding vector")
            return [[float(value) for value in vector] for vector in vectors]

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        return self._embed_batch([text])[0]

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text, **kwargs)

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("texts must contain only non-empty strings")
        return self._embed_batch(texts)

    async def aembed_texts(
        self,
        texts: list[str],
        **kwargs: Any,
    ) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_texts, texts, **kwargs)

    def close(self) -> None:
        """Close the worker gracefully, then terminate it if it does not exit."""

        if self._closed:
            return
        self._closed = True
        process = getattr(self, "_process", None)
        if process is None:
            return
        try:
            if process.poll() is None and process.stdin is not None:
                process.stdin.write('{"operation":"close"}\n')
                process.stdin.flush()
                process.wait(timeout=5)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        finally:
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()