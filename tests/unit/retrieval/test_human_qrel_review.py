import csv
from pathlib import Path

from experiments.retrieval.validate_human_qrels import (
    compare_reviews,
    validate_review_file,
    validate_reviewer_independence,
)

ROOT = Path(__file__).resolve().parents[3]


def make_context():
    query_id = "Q001"
    source = "experiments/retrieval/corpus/external/example.md"
    query = {
        "id": query_id,
        "scope_source": source,
        "query": "What does the source say?",
        "query_type": "external_conceptual",
        "split": "calibration",
        "fold_b_split": "test",
    }
    metadata = {
        source: {
            "title": "Example source",
            "url": "https://github.com/example/docs/blob/abc/example.md",
            "commit": "a" * 40,
        },
        "__documents__": {source: type("Doc", (), {"content": "The source says exactly this."})()},
    }
    expected = {query_id: query}
    row = {
        "query_id": query_id,
        "source_title": "Example source",
        "source_url": "https://github.com/example/docs/blob/abc/example.md",
        "source_commit": "a" * 40,
        "source_document": source,
        "query_type": "external_conceptual",
        "split": "calibration",
        "fold_b_split": "test",
        "scope_note": "Judge only the pinned source.",
        "query": "What does the source say?",
        "reviewer_answerability": "",
        "reviewer_grade": "",
        "reviewer_evidence_or_reason": "",
        "reviewer_notes": "",
        "reviewer_id": "",
        "review_status": "pending",
    }
    return expected, metadata, row


def write_review(path, row):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def test_pending_blinded_review_row_validates_without_provisional_labels(tmp_path):
    expected, metadata, row = make_context()
    path = tmp_path / "review.csv"
    write_review(path, row)

    result = validate_review_file(path, expected, metadata)

    assert result["issues"] == []
    assert result["pending"] == 1
    assert result["reviewed"] == 0


def test_completed_supported_review_requires_exact_source_evidence(tmp_path):
    expected, metadata, row = make_context()
    row.update(
        {
            "reviewer_answerability": "supported",
            "reviewer_grade": "3",
            "reviewer_evidence_or_reason": "The source says exactly this.",
            "reviewer_id": "reviewer-a",
            "review_status": "reviewed",
        }
    )
    path = tmp_path / "review.csv"
    write_review(path, row)

    result = validate_review_file(path, expected, metadata)

    assert result["issues"] == []
    assert result["reviewed"] == 1
    assert result["reviewer_ids"] == ["reviewer-a"]


def test_completed_review_requires_attributable_reviewer_identity(tmp_path):
    expected, metadata, row = make_context()
    row.update(
        {
            "reviewer_answerability": "supported",
            "reviewer_grade": "3",
            "reviewer_evidence_or_reason": "The source says exactly this.",
            "review_status": "reviewed",
        }
    )
    path = tmp_path / "review.csv"
    write_review(path, row)

    result = validate_review_file(path, expected, metadata)

    assert any("requires reviewer_id" in issue for issue in result["issues"])


def test_completed_review_rejects_non_source_quote_and_grade_mismatch(tmp_path):
    expected, metadata, row = make_context()
    row.update(
        {
            "reviewer_answerability": "supported",
            "reviewer_grade": "1",
            "reviewer_evidence_or_reason": "This quote is not in the source.",
            "reviewer_id": "reviewer-a",
            "review_status": "reviewed",
        }
    )
    path = tmp_path / "review.csv"
    write_review(path, row)

    result = validate_review_file(path, expected, metadata)

    assert any("supported should have evidence grade 2 or 3" in issue for issue in result["issues"])
    assert any("not an exact span" in issue for issue in result["issues"])


def test_two_reviewer_comparison_reports_answerability_and_grade_disagreements(tmp_path):
    expected, metadata, row_a = make_context()
    row_a.update(
        {
            "reviewer_answerability": "supported",
            "reviewer_grade": "3",
            "reviewer_evidence_or_reason": "The source says exactly this.",
            "reviewer_id": "reviewer-a",
            "review_status": "reviewed",
        }
    )
    row_b = dict(row_a)
    row_b.update(
        {
            "reviewer_answerability": "partial",
            "reviewer_grade": "1",
            "reviewer_id": "reviewer-b",
        }
    )
    path_a, path_b = tmp_path / "a.csv", tmp_path / "b.csv"
    write_review(path_a, row_a)
    write_review(path_b, row_b)

    first = validate_review_file(path_a, expected, metadata)
    second = validate_review_file(path_b, expected, metadata)
    disagreements = compare_reviews(first, second)

    assert disagreements == [{"query_id": "Q001", "fields": "answerability, grade"}]


def test_independent_review_requires_distinct_attributable_reviewer_ids():
    first = {"reviewer_ids": ["reviewer-a"]}
    second = {"reviewer_ids": ["reviewer-b"]}
    assert validate_reviewer_independence(first, second) == []

    assert validate_reviewer_independence(first, {"reviewer_ids": ["reviewer-a"]}) == [
        "Reviewer 1 and Reviewer 2 must have distinct reviewer_id values"
    ]
    assert validate_reviewer_independence(first, {"reviewer_ids": []}) == [
        "Reviewer 2 worksheet must identify exactly one reviewer_id"
    ]


def test_real_blinded_reviewer_worksheets_have_same_64_ids_and_no_provisional_fields():
    review_root = ROOT / "experiments/retrieval/corpus"
    files = [
        review_root / "HUMAN_QREL_REVIEWER_1.csv",
        review_root / "HUMAN_QREL_REVIEWER_2.csv",
    ]
    loaded = []
    for path in files:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            assert "provisional_answerable" not in (reader.fieldnames or [])
            assert "provisional_evidence" not in (reader.fieldnames or [])
            assert len(rows) == 64
            assert all(row["review_status"] == "pending" for row in rows)
            assert all(not row["reviewer_answerability"] for row in rows)
            loaded.append({row["query_id"] for row in rows})

    assert loaded[0] == loaded[1]


def test_real_blinded_answerability_worksheets_cover_64_questions_without_labels():
    review_root = ROOT / "experiments/retrieval/corpus"
    worksheet_ids = []
    forbidden_fields = {
        "answerable",
        "relevant_evidence",
        "unanswerable_reason",
        "split",
        "fold_b_split",
        "retrieval_score",
        "gate_decision",
    }
    for reviewer in (1, 2):
        path = review_root / f"HUMAN_ANSWERABILITY_REVIEWER_{reviewer}.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = set(reader.fieldnames or [])
        assert not (fields & forbidden_fields)
        assert len(rows) == 64
        assert len({row["question_id"] for row in rows}) == 64
        assert "reviewer_id" in fields
        assert all(row["review_status"] == "pending" for row in rows)
        assert all(not row["review_verdict"] for row in rows)
        assert all(row["origin_source_commit"] for row in rows)
        assert all(row["review_corpus_commit"] == "e149afef30cc4d6371ed5dca363646b81cd16ddd" for row in rows)
        worksheet_ids.append([row["question_id"] for row in rows])

    assert worksheet_ids[0] == worksheet_ids[1]