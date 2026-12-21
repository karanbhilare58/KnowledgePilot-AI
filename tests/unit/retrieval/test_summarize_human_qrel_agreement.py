import csv

import pytest

from experiments.retrieval.summarize_human_qrel_agreement import (
    build_agreement_summary,
    build_markdown_report,
    cohen_kappa,
    write_adjudication_queue,
)


def make_review_row(
    query_id: str,
    *,
    status: str,
    answerability: str = "",
    grade: str = "",
    notes: str = "",
) -> dict[str, str]:
    return {
        "query_id": query_id,
        "source_document": "source.md",
        "source_url": "https://example.com/source.md",
        "query": f"Question {query_id}?",
        "review_status": status,
        "reviewer_answerability": answerability,
        "reviewer_grade": grade,
        "reviewer_evidence_or_reason": "Exact supporting excerpt" if status == "reviewed" else "",
        "reviewer_notes": notes,
    }


def make_review(rows: dict[str, dict[str, str]], reviewer_id: str) -> dict:
    return {
        "rows": rows,
        "issues": [],
        "reviewer_ids": [reviewer_id],
        "expected": 5,
    }


def test_nominal_cohen_kappa_reports_perfect_agreement_and_confusion_matrix():
    result = cohen_kappa(
        ["supported", "partial", "unsupported", "supported"],
        ["supported", "partial", "unsupported", "supported"],
        ("supported", "partial", "unsupported"),
    )

    assert result["observations"] == 4
    assert result["observed_agreement"] == 1.0
    assert result["kappa"] == 1.0
    assert result["confusion_matrix"]["supported"]["supported"] == 2


def test_quadratic_weighted_kappa_counts_near_misses_less_than_large_errors():
    near = cohen_kappa([0, 3], [1, 3], (0, 1, 2, 3), quadratic_weights=True)
    far = cohen_kappa([0, 3], [3, 3], (0, 1, 2, 3), quadratic_weights=True)

    assert near["weighted"] is True
    assert near["observed_agreement"] > far["observed_agreement"]


def test_kappa_rejects_mismatched_lengths_and_unknown_categories():
    with pytest.raises(ValueError, match="equal length"):
        cohen_kappa(["supported"], [], ("supported", "partial"))

    with pytest.raises(ValueError, match="unknown categories"):
        cohen_kappa(["other"], ["supported"], ("supported", "partial"))


def test_agreement_summary_separates_aligned_disputed_flagged_and_pending_rows():
    first = make_review(
        {
            "Q001": make_review_row("Q001", status="reviewed", answerability="supported", grade="3"),
            "Q002": make_review_row("Q002", status="reviewed", answerability="supported", grade="3"),
            "Q003": make_review_row("Q003", status="needs_adjudication", notes="Ambiguous scope"),
            "Q004": make_review_row("Q004", status="pending"),
            "Q005": make_review_row("Q005", status="reviewed", answerability="partial", grade="2"),
        },
        "reviewer-a",
    )
    second = make_review(
        {
            "Q001": make_review_row("Q001", status="reviewed", answerability="supported", grade="3"),
            "Q002": make_review_row("Q002", status="reviewed", answerability="partial", grade="2"),
            "Q003": make_review_row("Q003", status="pending"),
            "Q004": make_review_row("Q004", status="pending"),
            "Q005": make_review_row("Q005", status="pending"),
        },
        "reviewer-b",
    )

    summary = build_agreement_summary(first, second, dataset_version="4.0.0")

    assert summary["review_status"] == "in_progress"
    assert summary["reviewed_by_both_count"] == 2
    assert summary["aligned_query_ids"] == ["Q001"]
    assert summary["disputed_query_ids"] == ["Q002"]
    assert summary["flagged_query_ids"] == ["Q003"]
    assert summary["pending_or_missing_query_ids"] == ["Q004", "Q005"]
    assert [row["query_id"] for row in summary["adjudication_queue"]] == ["Q002", "Q003"]
    assert summary["answerability_agreement"]["observations"] == 2
    assert summary["answerability_agreement"]["kappa"] == pytest.approx(0.0)


def test_invalid_reviewer_identity_disables_agreement_estimates():
    first = make_review(
        {"Q001": make_review_row("Q001", status="reviewed", answerability="supported", grade="3")},
        "same-reviewer",
    )
    second = make_review(
        {"Q001": make_review_row("Q001", status="reviewed", answerability="supported", grade="3")},
        "same-reviewer",
    )

    summary = build_agreement_summary(first, second, dataset_version="4.0.0")

    assert summary["review_status"] == "invalid"
    assert summary["answerability_agreement"] is None
    assert any("distinct reviewer_id" in issue for issue in summary["reviewer_identity_issues"])


def test_unstarted_blinded_worksheets_are_in_progress_not_invalid():
    first = make_review({"Q001": make_review_row("Q001", status="pending")}, "")
    second = make_review({"Q001": make_review_row("Q001", status="pending")}, "")
    first["reviewer_ids"] = []
    second["reviewer_ids"] = []

    summary = build_agreement_summary(first, second, dataset_version="4.0.0")

    assert summary["review_status"] == "in_progress"
    assert summary["pending_or_missing_count"] == 1
    assert summary["answerability_agreement"] is None
    assert summary["validation_issues"] == []
    assert len(summary["reviewer_identity_blockers"]) == 2
    report = build_markdown_report(summary)
    assert "## Reviewer setup" in report
    assert "## Validation issues" not in report


def test_report_and_adjudication_queue_are_written_with_only_disputed_rows(tmp_path):
    first = make_review(
        {"Q001": make_review_row("Q001", status="reviewed", answerability="supported", grade="3")},
        "reviewer-a",
    )
    second = make_review(
        {"Q001": make_review_row("Q001", status="reviewed", answerability="unsupported", grade="0")},
        "reviewer-b",
    )
    summary = build_agreement_summary(first, second, dataset_version="4.0.0")
    report = build_markdown_report(summary)
    queue_path = tmp_path / "queue.csv"

    write_adjudication_queue(queue_path, summary["adjudication_queue"])

    assert "Inter-reviewer agreement" in report
    assert "Q001" in report
    with queue_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["query_id"] == "Q001"
    assert rows[0]["reviewer_1_answerability"] == "supported"
    assert rows[0]["reviewer_2_answerability"] == "unsupported"