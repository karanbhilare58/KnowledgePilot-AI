import pytest

from experiments.generation.summarize_answer_evaluation_folds import (
    build_out_of_fold_summary,
    validate_full_fold_reports,
    wilson_interval,
)


def make_row(
    query_id: str,
    *,
    answerable: bool,
    outcome: str,
    gate_status: str,
    verdicts: list[str] | None = None,
) -> dict:
    return {
        "id": query_id,
        "answerable": answerable,
        "outcome": outcome,
        "gate_status": gate_status,
        "gate_reason": gate_status,
        "retrieval_succeeded": True,
        "error_stage": None,
        "semantic_verdicts": verdicts or [],
        "latency_ms": {
            "retrieval": 2.0,
            "generation_provider": 10.0,
            "semantic_verification": 5.0,
            "end_to_end": 20.0,
        },
        "provider_calls": {"generation": 1, "verification": 1},
    }


def make_report(fold_id: str, rows: list[dict], *, test_source: str) -> dict:
    for row in rows:
        row["scope_source"] = test_source
    return {
        "dataset_version": "4.0.0",
        "fold_id": fold_id,
        "evaluation_mode": "full_held_out",
        "query_count": len(rows),
        "answerable_query_count": sum(row["answerable"] for row in rows),
        "unanswerable_query_count": sum(not row["answerable"] for row in rows),
        "queries": rows,
        "answer_model": "model-a",
        "verifier_model": "model-a",
        "embedding_model": "embedding-model",
        "device": "cpu",
        "chunk_size": 400,
        "chunk_overlap": 60,
        "top_k": 10,
        "candidate_k": 10,
        "max_passages": 8,
        "max_context_characters": 8_000,
        "max_completion_tokens": 1_024,
        "verifier_max_completion_tokens": 512,
        "provider": "groq",
        "calibration_documents": [f"{fold_id}-calibration.md"],
        "test_documents": [test_source],
        "evidence_gate": {
            "threshold": 0.03,
            "calibration_query_count": 2,
            "calibration_diagnostic": {"best_in_sample_balanced_accuracy": 0.5},
            "held_out_test": {"balanced_accuracy": 0.5},
        },
        "citations": {
            "cited_chunk_count": 2,
            "relevant_cited_chunk_count": 1,
            "gold_evidence_span_count": 2,
            "gold_evidence_spans_covered": 1,
            "unanswerable_citation_count": 1,
            "unanswerable_queries_with_citations": 1,
        },
        "limitations": "Provisional labels; no canonical answers.",
    }


def test_out_of_fold_summary_aggregates_counts_and_recomputes_rates():
    fold_a = make_report(
        "fold_a",
        [
            make_row("A1", answerable=True, outcome="answered", gate_status="sufficient", verdicts=["supported"]),
            make_row("A2", answerable=False, outcome="abstained", gate_status="insufficient"),
        ],
        test_source="source-a.md",
    )
    fold_b = make_report(
        "fold_b",
        [
            make_row("B1", answerable=True, outcome="abstained", gate_status="insufficient", verdicts=["contradicted"]),
            make_row("B2", answerable=False, outcome="answered", gate_status="sufficient", verdicts=["insufficient"]),
        ],
        test_source="source-b.md",
    )

    summary = build_out_of_fold_summary([fold_b, fold_a])

    assert summary["query_count"] == 4
    assert summary["answerable_query_count"] == 2
    assert summary["unanswerable_query_count"] == 2
    assert summary["answerability"]["accuracy_on_successful_decisions"] == 0.5
    assert summary["answerability"]["balanced_accuracy_on_successful_decisions"] == 0.5
    assert summary["citations"]["all_query_citation_precision"] == pytest.approx(0.5)
    assert summary["citations"]["answerable_query_citation_precision"] == pytest.approx(1.0)
    assert summary["citations"]["answerable_query_citation_recall"] == pytest.approx(0.5)
    assert summary["gate_out_of_fold"]["balanced_accuracy"] == 0.5
    assert summary["semantic_verification"]["claim_count"] == 3
    assert summary["provider_calls"] == {"generation": 4, "verification": 4}
    assert summary["provider_quota_limited_query_count"] == 0
    assert [fold["fold_id"] for fold in summary["folds"]] == ["fold_a", "fold_b"]


def test_out_of_fold_summary_flags_provider_daily_quota_failures():
    fold_a = make_report(
        "fold_a",
        [make_row("A1", answerable=True, outcome="error", gate_status="sufficient")],
        test_source="source-a.md",
    )
    fold_b = make_report(
        "fold_b",
        [make_row("B1", answerable=False, outcome="abstained", gate_status="insufficient")],
        test_source="source-b.md",
    )
    fold_a["queries"][0]["error_message"] = (
        "Groq limit reached on tokens per day (TPD)"
    )

    summary = build_out_of_fold_summary([fold_a, fold_b])

    assert summary["provider_quota_limited_query_count"] == 1


def test_gate_summary_reports_false_accept_and_false_abstention_intervals():
    fold_a = make_report(
        "fold_a",
        [
            make_row("A1", answerable=True, outcome="answered", gate_status="sufficient"),
            make_row("A2", answerable=True, outcome="abstained", gate_status="insufficient"),
            make_row("A3", answerable=False, outcome="answered", gate_status="sufficient"),
            make_row("A4", answerable=False, outcome="abstained", gate_status="insufficient"),
        ],
        test_source="source-a.md",
    )
    fold_b = make_report(
        "fold_b",
        [
            make_row("B1", answerable=True, outcome="answered", gate_status="sufficient"),
            make_row("B2", answerable=False, outcome="abstained", gate_status="insufficient"),
        ],
        test_source="source-b.md",
    )

    summary = build_out_of_fold_summary([fold_a, fold_b])
    gate = summary["gate_out_of_fold"]

    assert gate["false_acceptance_count"] == 1
    assert gate["false_abstention_count"] == 1
    assert gate["false_acceptance_rate"] == pytest.approx(1 / 3)
    assert gate["false_abstention_rate"] == pytest.approx(1 / 3)
    assert gate["false_acceptance_rate_wilson_95"]["lower"] < 1 / 3
    assert gate["false_acceptance_rate_wilson_95"]["upper"] > 1 / 3
    assert summary["folds"][0]["held_out_gate"]["false_acceptance_count"] == 1


def test_wilson_interval_handles_zero_events_and_invalid_counts():
    interval = wilson_interval(0, 16)

    assert interval is not None
    assert interval["lower"] == 0.0
    assert interval["upper"] == pytest.approx(0.1936, abs=0.001)
    assert wilson_interval(0, 0) is None

    with pytest.raises(ValueError, match="0 <= successes <= trials"):
        wilson_interval(2, 1)

    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(1, 2, confidence=1.0)


def test_full_fold_validation_requires_expected_non_overlapping_queries():
    dataset = {
        "version": "4.0.0",
        "external_corpus": {
            "folds": [
                {
                    "fold_id": "fold_a",
                    "calibration_source_documents": ["cal-a.md"],
                    "test_source_documents": ["test-a.md"],
                },
                {
                    "fold_id": "fold_b",
                    "calibration_source_documents": ["cal-b.md"],
                    "test_source_documents": ["test-b.md"],
                },
            ]
        },
        "queries": [
            {"id": "A1", "scope_source": "test-a.md", "answerable": True},
            {"id": "B1", "scope_source": "test-b.md", "answerable": False},
        ],
    }
    fold_a = make_report(
        "fold_a",
        [make_row("A1", answerable=True, outcome="answered", gate_status="sufficient")],
        test_source="test-a.md",
    )
    fold_b = make_report(
        "fold_b",
        [make_row("B1", answerable=False, outcome="abstained", gate_status="insufficient")],
        test_source="test-b.md",
    )

    validate_full_fold_reports([fold_a, fold_b], dataset=dataset)

    fold_a["queries"][0]["answerable"] = False
    with pytest.raises(ValueError, match="answerability label differs"):
        validate_full_fold_reports([fold_a, fold_b], dataset=dataset)

    fold_a["queries"][0]["answerable"] = True
    fold_b["queries"][0]["id"] = "A1"
    with pytest.raises(ValueError, match="expected held-out query"):
        validate_full_fold_reports([fold_a, fold_b], dataset=dataset)


def test_fold_validation_rejects_smoke_reports():
    dataset = {
        "version": "4.0.0",
        "external_corpus": {
            "folds": [
                {"fold_id": "fold_a", "test_source_documents": ["test-a.md"]},
                {"fold_id": "fold_b", "test_source_documents": ["test-b.md"]},
            ]
        },
        "queries": [
            {"id": "A1", "scope_source": "test-a.md", "answerable": True},
            {"id": "B1", "scope_source": "test-b.md", "answerable": False},
        ],
    }
    fold_a = make_report(
        "fold_a",
        [make_row("A1", answerable=True, outcome="answered", gate_status="sufficient")],
        test_source="test-a.md",
    )
    fold_b = make_report(
        "fold_b",
        [make_row("B1", answerable=False, outcome="abstained", gate_status="insufficient")],
        test_source="test-b.md",
    )
    fold_b["evaluation_mode"] = "smoke"

    with pytest.raises(ValueError, match="not a full held-out"):
        validate_full_fold_reports([fold_a, fold_b], dataset=dataset)