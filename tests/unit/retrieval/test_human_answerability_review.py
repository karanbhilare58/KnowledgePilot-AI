import csv
from pathlib import Path

import pytest

from experiments.retrieval.validate_human_answerability_reviews import (
    VERDICTS,
    build_answerability_agreement,
    build_markdown_report,
    validate_answerability_review_file,
    validate_reviewer_independence,
    write_adjudication_queue,
)

CORPUS_COMMIT = "e149afef30cc4d6371ed5dca363646b81cd16ddd"
FIELDS = [
    "question_id", "question", "query_type", "origin_source_path",
    "origin_source_title", "origin_source_url", "origin_repository",
    "origin_source_commit", "origin_source_license", "review_corpus_scope",
    "review_corpus_commit", "reviewer_id", "review_verdict",
    "evidence_source_path", "evidence_locator", "exact_evidence_quote",
    "rationale", "confidence", "reviewer_notes", "review_status",
]


def make_context():
    origin = "docs/source-a.md"
    second = "docs/source-b.md"
    questions = {
        f"Q{i:03d}": {
            "id": f"Q{i:03d}",
            "query": f"Question {i}?",
            "query_type": "external_conceptual",
            "scope_source": origin,
        }
        for i in range(1, 5)
    }
    metadata = {
        origin: {
            "title": "Source A", "url": "https://example.com/a",
            "repository": "example/a", "commit": "a" * 40, "license": "MIT",
        },
        second: {
            "title": "Source B", "url": "https://example.com/b",
            "repository": "example/b", "commit": "b" * 40, "license": "MIT",
        },
        "__documents__": {
            origin: type("Document", (), {"content": "The answer is documented in source A."})(),
            second: type("Document", (), {"content": "Source B contains a separate exact statement."})(),
        },
    }
    return questions, metadata, [origin, second]


def make_row(question_id="Q001", *, reviewer_id="", status="pending", verdict=""):
    questions, metadata, _ = make_context()
    question = questions[question_id]
    origin = question["scope_source"]
    meta = metadata[origin]
    return {
        "question_id": question_id,
        "question": question["query"],
        "query_type": question["query_type"],
        "origin_source_path": origin,
        "origin_source_title": meta["title"],
        "origin_source_url": meta["url"],
        "origin_repository": meta["repository"],
        "origin_source_commit": meta["commit"],
        "origin_source_license": meta["license"],
        "review_corpus_scope": "all 2 documents listed in evaluation_dataset_v4.json",
        "review_corpus_commit": CORPUS_COMMIT,
        "reviewer_id": reviewer_id,
        "review_verdict": verdict,
        "evidence_source_path": "",
        "evidence_locator": "",
        "exact_evidence_quote": "",
        "rationale": "",
        "confidence": "",
        "reviewer_notes": "",
        "review_status": status,
    }


def write_rows(path: Path, rows: list[dict[str, str]]):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(path, rows):
    questions, metadata, documents = make_context()
    write_rows(path, rows)
    return validate_answerability_review_file(path, questions, metadata, documents)


def completed_row(question_id, reviewer_id, verdict):
    row = make_row(question_id, reviewer_id=reviewer_id, status="reviewed", verdict=verdict)
    row.update(
        {
            "evidence_source_path": "docs/source-a.md",
            "evidence_locator": "paragraph 1",
            "exact_evidence_quote": "The answer is documented in source A.",
            "rationale": "The quote directly establishes the requested fact.",
            "confidence": "high",
        }
    )
    return row


def make_valid_review(rows, reviewer_id):
    return {
        "rows": {row["question_id"]: row for row in rows},
        "issues": [],
        "reviewed": sum(row["review_status"] == "reviewed" for row in rows),
        "pending": sum(row["review_status"] == "pending" for row in rows),
        "needs_adjudication": sum(row["review_status"] == "needs_adjudication" for row in rows),
        "reviewer_ids": [reviewer_id],
        "expected": len(rows),
    }


def test_unstarted_answerability_worksheets_are_valid_but_in_progress(tmp_path):
    rows = [make_row(f"Q{i:03d}") for i in range(1, 5)]
    first = validate(tmp_path / "review.csv", rows)

    assert first["issues"] == []
    assert first["pending"] == 4
    second = make_valid_review(rows, "reviewer-b")
    summary = build_answerability_agreement(
        first, second, dataset_version="4.0.0"
    )
    assert summary["review_status"] == "in_progress"
    assert summary["cohen_kappa"] is None
    assert "Reviewer setup" in build_markdown_report(summary)


def test_completed_review_accepts_exact_quote_from_any_corpus_document(tmp_path):
    row = completed_row("Q001", "reviewer-a", "sufficient")
    row.update(
        {
            "evidence_source_path": "docs/source-b.md",
            "evidence_locator": "paragraph 1",
            "exact_evidence_quote": "Source B contains a separate exact statement.",
        }
    )
    rows = [row] + [make_row(f"Q{i:03d}") for i in range(2, 5)]
    result = validate(tmp_path / "review.csv", rows)

    assert result["issues"] == []
    assert result["reviewed"] == 1
    assert result["reviewer_ids"] == ["reviewer-a"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("origin_source_commit", "f" * 40, "origin_source_commit changed"),
        ("evidence_source_path", "docs/not-in-corpus.md", "outside the frozen corpus"),
        ("exact_evidence_quote", "A fabricated quotation.", "not an exact span"),
    ],
)
def test_review_rejects_metadata_drift_or_unverifiable_evidence(
    tmp_path, field, value, message
):
    row = completed_row("Q001", "reviewer-a", "sufficient")
    row[field] = value
    result = validate(tmp_path / "review.csv", [row])
    assert any(message in issue for issue in result["issues"])


def test_review_requires_one_consistent_reviewer_id(tmp_path):
    rows = [
        completed_row("Q001", "reviewer-a", "sufficient"),
        completed_row("Q002", "reviewer-b", "insufficient"),
    ]
    result = validate(tmp_path / "review.csv", rows)
    assert any("one reviewer consistently" in issue for issue in result["issues"])


def test_conflicting_verdict_requires_two_exact_passage_quotes(tmp_path):
    row = completed_row("Q001", "reviewer-a", "conflicting")
    result = validate(
        tmp_path / "review.csv",
        [row] + [make_row(f"Q{i:03d}") for i in range(2, 5)],
    )
    assert any("requires at least two exact evidence quotes" in issue for issue in result["issues"])


def test_independent_reviews_require_distinct_reviewer_ids():
    first = {"reviewer_ids": ["reviewer-a"]}
    second = {"reviewer_ids": ["reviewer-b"]}
    assert validate_reviewer_independence(first, second) == []
    assert "distinct reviewer_id" in validate_reviewer_independence(
        first, {"reviewer_ids": ["reviewer-a"]}
    )[0]


def test_pairwise_summary_calculates_nominal_kappa_and_dispute_queue(tmp_path):
    first_rows = [
        completed_row(f"Q{i:03d}", "reviewer-a", verdict)
        for i, verdict in enumerate(VERDICTS, start=1)
    ]
    second_verdicts = ["sufficient", "insufficient", "conflicting", "conflicting"]
    second_rows = [
        completed_row(f"Q{i:03d}", "reviewer-b", verdict)
        for i, verdict in enumerate(second_verdicts, start=1)
    ]
    first = make_valid_review(first_rows, "reviewer-a")
    second = make_valid_review(second_rows, "reviewer-b")

    summary = build_answerability_agreement(
        first, second, dataset_version="4.0.0"
    )

    assert summary["review_status"] == "in_progress"
    assert summary["reviewed_by_both_count"] == 4
    assert summary["aligned_count"] == 3
    assert summary["disputed_question_ids"] == ["Q004"]
    assert summary["exact_agreement"] == pytest.approx(0.75)
    assert summary["cohen_kappa"]["observations"] == 4
    assert len(summary["adjudication_queue"]) == 1

    queue_path = tmp_path / "adjudication.csv"
    write_adjudication_queue(queue_path, summary["adjudication_queue"])
    with queue_path.open(encoding="utf-8", newline="") as handle:
        queue = list(csv.DictReader(handle))
    assert queue[0]["question_id"] == "Q004"
    assert queue[0]["reviewer_1_verdict"] == "ambiguous"
    assert queue[0]["reviewer_2_verdict"] == "conflicting"


def test_low_confidence_agreement_is_still_reported_but_queued_for_adjudication():
    first_row = completed_row("Q001", "reviewer-a", "sufficient")
    second_row = completed_row("Q001", "reviewer-b", "sufficient")
    first_row["confidence"] = "low"
    first = make_valid_review([first_row], "reviewer-a")
    second = make_valid_review([second_row], "reviewer-b")

    summary = build_answerability_agreement(
        first, second, dataset_version="4.0.0"
    )

    assert summary["exact_agreement"] == 1.0
    assert summary["aligned_count"] == 1
    assert summary["low_confidence_question_ids"] == ["Q001"]
    assert summary["review_status"] == "in_progress"
    assert summary["adjudication_queue"][0]["question_id"] == "Q001"


def test_real_answerability_worksheets_have_identity_field_and_stay_blinded():
    root = Path(__file__).resolve().parents[3] / "experiments/retrieval/corpus"
    ids = []
    for reviewer in (1, 2):
        path = root / f"HUMAN_ANSWERABILITY_REVIEWER_{reviewer}.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = set(reader.fieldnames or [])
        assert "reviewer_id" in fields
        assert "answerable" not in fields
        assert "relevant_evidence" not in fields
        assert len(rows) == 64
        assert all(row["review_status"] == "pending" for row in rows)
        assert all(not row["reviewer_id"] for row in rows)
        ids.append([row["question_id"] for row in rows])
    assert ids[0] == ids[1]