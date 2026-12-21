"""Shared dataset and pinned-source loader for qrel audit workflows.

This module is deliberately neutral: AI auditing and the optional legacy human
review tools consume the same evaluation dataset without depending on one
another.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.retrieval.run_retrieval_evaluation import load_documents

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "experiments/retrieval/evaluation_dataset_v4.json"


def load_external_context() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load v4 external questions, source metadata, and normalized source text."""

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if dataset.get("version") != "4.0.0":
        raise ValueError("Qrel audit currently expects evaluation dataset v4")
    metadata = dataset["document_metadata"]
    queries = {
        item["id"]: item
        for item in dataset["queries"]
        if item.get("scope_source")
    }
    documents = load_documents(dataset["documents"])
    return dataset, queries, {**metadata, "__documents__": documents}