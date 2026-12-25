"""Offline tests for unified metric reporting and provenance checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.evaluation.ragas.unified_report import (
    build_unified_report,
    render_markdown,
    write_unified_report,
)

DATASET_HASH = "a" * 64


def faithfulness_report(*, dataset_hash: str = DATASET_HASH) -> dict:
    return {
        "schema_version": "ragas-faithfulness-report-v1",
        "metric": "faithfulness",
        "run_timestamp_utc": "2026-12-25T04:00:00+00:00",
        "provider": "groq",
        "judge_model": "judge-a",
        "input_metadata": {
            "dataset_sha256": dataset_hash,
            "dataset_version": "4.0.0",
            "fold_id": "fold_a",
        },
        "input_sample_count": 2,
        "scored_count": 1,
        "error_count": 1,
        "invalid_score_count": 0,
        "mean_faithfulness": 0.9,
        "results": [
            {"sample_id": "Q1", "status": "scored", "score": 0.9, "error_type": None},
            {"sample_id": "Q2", "status": "error", "score": None, "error_type": "TimeoutError"},
        ],
    }


def context_report(*, dataset_hash: str = DATASET_HASH) -> dict:
    rows = [
        {"query_id": "Q1", "status": "scored", "score": 0.8, "error_type": None},
        {"query_id": "Q2", "status": "no_retrieved_context", "score": None, "error_type": None},
    ]
    return {
        "schema_version": "ragas-context-metrics-report-v1",
        "run_timestamp_utc": "2026-12-25T04:05:00+00:00",
        "provider": "groq",
        "judge_model": "judge-b",
        "dataset_version": "4.0.0",
        "dataset_sha256": dataset_hash,
        "split": "test",
        "fold_ids": ["fold_a"],
        "approved_reference_count": 1,
        "retrieval_record_count": 2,
        "matched_query_count": 1,
        "expected_test_query_count": 2,
        "retrieval_query_ids_without_reference_answers": ["Q2"],
        "context_precision": {
            "sample_count": 2,
            "scored_count": 1,
            "error_count": 0,
            "invalid_score_count": 0,
            "no_retrieved_context_count": 1,
            "mean": 0.8,
            "results": rows,
        },
        "context_recall": {
            "sample_count": 2,
            "scored_count": 1,
            "error_count": 0,
            "invalid_score_count": 0,
            "no_retrieved_context_count": 1,
            "mean": 0.7,
            "results": [
                {"query_id": "Q1", "status": "scored", "score": 0.7, "error_type": None},
                {"query_id": "Q2", "status": "no_retrieved_context", "score": None, "error_type": None},
            ],
        },
    }


def answer_report(*, dataset_hash: str = DATASET_HASH) -> dict:
    return {
        "schema_version": "ragas-answer-metrics-report-v1",
        "run_timestamp_utc": "2026-12-25T04:10:00+00:00",
        "provider": "groq",
        "judge_model": "judge-c",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dimension": 384,
        "input_metadata": {
            "dataset_sha256": dataset_hash,
            "dataset_version": "4.0.0",
            "fold_id": "fold_a",
        },
        "input_sample_count": 2,
        "answer_relevancy": {
            "status": "partial",
            "sample_count": 2,
            "scored_count": 1,
            "error_count": 1,
            "invalid_score_count": 0,
            "mean": 0.95,
            "results": [
                {"sample_id": "Q1", "status": "scored", "score": 0.95, "error_type": None},
                {"sample_id": "Q2", "status": "error", "score": None, "error_type": "TimeoutError"},
            ],
        },
        "answer_correctness": {
            "status": "blocked_missing_approved_references",
            "sample_count": 0,
            "scored_count": 0,
            "error_count": 0,
            "invalid_score_count": 0,
            "mean": None,
            "results": [],
            "note": "Reference review pending.",
        },
    }


def test_build_report_keeps_metric_denominators_separate_and_missing_as_missing():
    report = build_unified_report(
        faithfulness_report=faithfulness_report(),
        context_report=context_report(),
        answer_report=answer_report(),
    )

    metrics = report["metrics"]
    assert metrics["faithfulness"]["mean"] == 0.9
    assert metrics["faithfulness"]["score_coverage"] == 0.5
    assert metrics["context_precision"]["score_coverage"] == 0.5
    assert metrics["context_precision"]["no_retrieved_context_count"] == 1
    assert metrics["answer_relevancy"]["score_coverage"] == 0.5
    assert metrics["answer_correctness"]["status"] == "blocked_missing_approved_references"
    assert metrics["answer_correctness"]["mean"] is None
    assert metrics["answer_correctness"]["sample_count"] == 0
    assert metrics["answer_correctness"]["error_count"] == 0
    assert metrics["answer_correctness"]["results"] == []


def test_build_report_records_absent_metrics_without_zero_scores():
    report = build_unified_report(answer_report=answer_report())

    for name in ("faithfulness", "context_precision", "context_recall"):
        assert report["metrics"][name]["status"] == "not_provided"
        assert report["metrics"][name]["mean"] is None
        assert report["metrics"][name]["score_coverage"] is None


def test_build_report_rejects_different_dataset_hashes():
    with pytest.raises(ValueError, match="different dataset SHA-256"):
        build_unified_report(
            faithfulness_report=faithfulness_report(),
            answer_report=answer_report(dataset_hash="b" * 64),
        )


def test_build_report_rejects_different_dataset_versions():
    answer = answer_report()
    answer["input_metadata"]["dataset_version"] = "3.0.0"

    with pytest.raises(ValueError, match="different dataset versions"):
        build_unified_report(
            faithfulness_report=faithfulness_report(),
            answer_report=answer,
        )


def test_build_report_rejects_result_count_mismatch():
    faithfulness = faithfulness_report()
    faithfulness["results"].pop()

    with pytest.raises(ValueError, match="results has 1 rows but sample_count is 2"):
        build_unified_report(faithfulness_report=faithfulness)


def test_build_report_rejects_missing_status_rows_even_when_result_list_is_empty():
    faithfulness = faithfulness_report()
    faithfulness["results"] = []

    with pytest.raises(ValueError, match="results has 0 rows but sample_count is 2"):
        build_unified_report(faithfulness_report=faithfulness)


def test_build_report_rejects_duplicate_case_ids():
    faithfulness = faithfulness_report()
    faithfulness["results"][1]["sample_id"] = "Q1"

    with pytest.raises(ValueError, match="duplicate result ID"):
        build_unified_report(faithfulness_report=faithfulness)


def test_build_report_rejects_a_mean_that_does_not_match_case_scores():
    faithfulness = faithfulness_report()
    faithfulness["mean_faithfulness"] = 0.2

    with pytest.raises(ValueError, match="does not match its scored per-case rows"):
        build_unified_report(faithfulness_report=faithfulness)


def test_render_markdown_includes_statuses_coverage_and_limitations():
    report = build_unified_report(
        faithfulness_report=faithfulness_report(),
        context_report=context_report(),
        answer_report=answer_report(),
    )

    markdown = render_markdown(report)
    assert "Faithfulness" in markdown
    assert "0.9000" in markdown
    assert "blocked_missing_approved_references" in markdown
    assert "100.0%" in markdown
    assert "must not be averaged across metric families" in markdown
    assert "Q2" in markdown


def test_write_unified_report_creates_json_and_markdown(tmp_path: Path):
    faithfulness_path = tmp_path / "faithfulness.json"
    faithfulness_path.write_text(json.dumps(faithfulness_report()), encoding="utf-8")
    answer_path = tmp_path / "answer.json"
    answer_path.write_text(json.dumps(answer_report()), encoding="utf-8")
    output_json = tmp_path / "output" / "unified.json"
    output_markdown = tmp_path / "output" / "unified.md"

    report = write_unified_report(
        faithfulness_path=faithfulness_path,
        context_path=None,
        answer_path=answer_path,
        output_json=output_json,
        output_markdown=output_markdown,
    )

    saved = json.loads(output_json.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "ragas-unified-evaluation-report-v1"
    assert saved["provenance"]["dataset_sha256"] == DATASET_HASH
    assert output_markdown.is_file()
    assert "Unified RAG Evaluation Report" in output_markdown.read_text(encoding="utf-8")
    assert report["metrics"]["answer_relevancy"]["mean"] == 0.95


def test_build_report_requires_at_least_one_metric_report():
    with pytest.raises(ValueError, match="at least one completed metric report"):
        build_unified_report()