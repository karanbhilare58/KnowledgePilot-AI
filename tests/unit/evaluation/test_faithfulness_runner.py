"""Ragas-environment tests for versioned faithfulness JSONL input loading."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("ragas")

from experiments.evaluation.ragas.faithfulness import (
    FAITHFULNESS_INPUT_SCHEMA_VERSION,
)
from experiments.evaluation.ragas.run_faithfulness import (
    load_faithfulness_inputs,
)


def sample_record(sample_id: str = "Q-001") -> dict:
    return {
        "record_type": "sample",
        "schema_version": FAITHFULNESS_INPUT_SCHEMA_VERSION,
        "sample_id": sample_id,
        "user_input": "What is a ConfigMap?",
        "response": "A ConfigMap stores non-confidential configuration data.",
        "retrieved_contexts": [
            {
                "evidence_id": "chunk-1",
                "rank": 1,
                "source": "docs/config.md",
                "page_number": None,
                "text": "A ConfigMap stores non-confidential configuration data.",
            }
        ],
        "dataset_version": "4.0.0",
        "fold_id": "fold_a",
        "provider": "groq",
        "model": "test-model",
        "embedding_model": "test-embedding",
    }


def write_export(path, records: list[dict]) -> None:
    header = {
        "record_type": "metadata",
        "schema_version": FAITHFULNESS_INPUT_SCHEMA_VERSION,
        "metadata": {"dataset_version": "4.0.0", "fold_id": "fold_a"},
    }
    lines = [json.dumps(header), *(json.dumps(record) for record in records)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_loader_reads_versioned_inputs_and_preserves_metadata(tmp_path) -> None:
    path = tmp_path / "inputs.jsonl"
    write_export(path, [sample_record()])

    metadata, samples = load_faithfulness_inputs(path)

    assert metadata == {"dataset_version": "4.0.0", "fold_id": "fold_a"}
    assert [item.sample_id for item in samples] == ["Q-001"]
    assert samples[0].retrieved_contexts[0].text.startswith("A ConfigMap")


def test_loader_rejects_duplicate_sample_ids(tmp_path) -> None:
    path = tmp_path / "inputs.jsonl"
    write_export(path, [sample_record(), sample_record()])

    with pytest.raises(ValueError, match="Duplicate faithfulness sample ID"):
        load_faithfulness_inputs(path)


def test_loader_rejects_unsupported_header(tmp_path) -> None:
    path = tmp_path / "inputs.jsonl"
    path.write_text(json.dumps({"record_type": "metadata"}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported or missing"):
        load_faithfulness_inputs(path)


def test_loader_rejects_empty_dataset(tmp_path) -> None:
    path = tmp_path / "inputs.jsonl"
    write_export(path, [])

    with pytest.raises(ValueError, match="no answered samples"):
        load_faithfulness_inputs(path)