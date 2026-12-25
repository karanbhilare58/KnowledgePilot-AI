"""Lifecycle and protocol tests for the project-BGE Ragas adapter."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("ragas")

from experiments.evaluation.ragas.bge_embeddings import ProjectBgeEmbeddings


def create_fake_project_worker(tmp_path: Path, *, response: str | None = None) -> None:
    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    response_logic = response or "[[float(len(text)), 0.25, 0.5] for text in texts]"
    script = f'''#!/usr/bin/env python3
import json
import sys
print(json.dumps({{"ready": True, "model": "BAAI/bge-small-en-v1.5", "dimension": 3}}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request.get("operation") == "close":
        print(json.dumps({{"closed": True}}), flush=True)
        break
    texts = request.get("texts", [])
    print(json.dumps({{"request_id": request.get("request_id"), "embeddings": {response_logic}}}), flush=True)
'''
    python.write_text(script, encoding="utf-8")
    python.chmod(0o755)


def test_adapter_uses_worker_for_sync_and_async_embeddings(tmp_path: Path) -> None:
    create_fake_project_worker(tmp_path)
    adapter = ProjectBgeEmbeddings(project_root=tmp_path)
    try:
        assert adapter.dimension == 3
        assert adapter.embed_text("abc") == [3.0, 0.25, 0.5]
        assert adapter.embed_texts(["a", "abcd"]) == [
            [1.0, 0.25, 0.5],
            [4.0, 0.25, 0.5],
        ]
        vectors = asyncio.run(adapter.aembed_texts(["xy", "xyz"]))
        assert vectors == [[2.0, 0.25, 0.5], [3.0, 0.25, 0.5]]
    finally:
        adapter.close()

    assert adapter._process.poll() is not None


def test_adapter_rejects_empty_inputs_before_worker_call(tmp_path: Path) -> None:
    create_fake_project_worker(tmp_path)
    adapter = ProjectBgeEmbeddings(project_root=tmp_path)
    try:
        with pytest.raises(ValueError, match="non-empty string"):
            adapter.embed_text(" ")
        with pytest.raises(ValueError, match="non-empty strings"):
            adapter.embed_texts(["valid", " "])
    finally:
        adapter.close()


def test_adapter_closes_worker_context_manager(tmp_path: Path) -> None:
    create_fake_project_worker(tmp_path)

    with ProjectBgeEmbeddings(project_root=tmp_path) as adapter:
        assert adapter.embed_text("abc")[0] == 3.0
        process = adapter._process

    assert process.poll() is not None


def test_adapter_rejects_missing_project_python(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Project Python environment"):
        ProjectBgeEmbeddings(project_root=tmp_path)