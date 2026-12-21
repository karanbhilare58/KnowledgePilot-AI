import csv
from pathlib import Path

from experiments.retrieval.qrel_dataset import load_external_context
from experiments.retrieval.validate_ai_qrel_review import validate_ai_review_file

ROOT = Path(__file__).resolve().parents[3]


def test_ai_review_validator_accepts_exact_pinned_source_evidence(tmp_path):
    source = "experiments/retrieval/corpus/external/example.md"
    query_id = "Q001"
    query = {
        "id": query_id,
        "scope_source": source,
        "query": "What does the source say?",
        "query_type": "external_conceptual",
        "split": "calibration",
        "fold_b_split": "test",
        "answerable": True,
        "relevant_evidence": [{"evidence": "The source says exactly this.", "grade": 3}],
    }
    metadata = {
        source: {
            "title": "Example source",
            "url": "https://github.com/example/docs/blob/abc/example.md",
            "commit": "a" * 40,
        },
        "__documents__": {
            source: type("Doc", (), {"content": "The source says exactly this."})()
        },
    }
    row = {
        "query_id": query_id,
        "source_title": "Example source",
        "source_url": "https://github.com/example/docs/blob/abc/example.md",
        "source_commit": "a" * 40,
        "source_document": source,
        "query_type": "external_conceptual",
        "split": "calibration",
        "fold_b_split": "test",
        "scope_note": "Pinned source only.",
        "query": "What does the source say?",
        "ai_answerability": "supported",
        "ai_grade": "3",
        "ai_evidence_or_reason": "The source says exactly this.",
        "ai_notes": "Direct answer.",
        "audit_confidence": "high",
        "audit_status": "audited",
        "audit_method": "AI source-grounded review",
        "auditor": "GPT-6 (AI; not a human reviewer)",
    }
    path = tmp_path / "ai_review.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    result = validate_ai_review_file(path, {query_id: query}, metadata)

    assert result["issues"] == []
    assert result["reviewed"] == 1


def test_committed_ai_audit_covers_all_64_rows_and_exact_quotes():
    from experiments.retrieval.validate_ai_qrel_review import AI_REVIEW_PATH

    _, queries, metadata = load_external_context()
    result = validate_ai_review_file(AI_REVIEW_PATH, queries, metadata)

    assert result["reviewed"] == 64
    assert result["issues"] == []
    assert result["label_disagreements"] == []
    assert result["grade_disagreements"] == []


def test_ai_label_disagreement_fails_validation(tmp_path):
    source = "experiments/retrieval/corpus/external/example.md"
    query_id = "Q001"
    query = {
        "id": query_id,
        "scope_source": source,
        "query": "What does the source say?",
        "query_type": "external_conceptual",
        "split": "calibration",
        "fold_b_split": "test",
        "answerable": True,
    }
    metadata = {
        source: {
            "title": "Example source",
            "url": "https://github.com/example/docs/blob/abc/example.md",
            "commit": "a" * 40,
        },
        "__documents__": {
            source: type("Doc", (), {"content": "The source says exactly this."})()
        },
    }
    row = {
        "query_id": query_id,
        "source_title": "Example source",
        "source_url": "https://github.com/example/docs/blob/abc/example.md",
        "source_commit": "a" * 40,
        "source_document": source,
        "query_type": "external_conceptual",
        "split": "calibration",
        "fold_b_split": "test",
        "scope_note": "Pinned source only.",
        "query": "What does the source say?",
        "ai_answerability": "unsupported",
        "ai_grade": "0",
        "ai_evidence_or_reason": "The source does not support the requested fact.",
        "ai_notes": "Source-scoped disagreement for validator regression test.",
        "audit_confidence": "medium",
        "audit_status": "audited",
        "audit_method": "AI source-grounded review",
        "auditor": "GPT-6 (AI; not a human reviewer)",
    }
    path = tmp_path / "ai_review.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    result = validate_ai_review_file(path, {query_id: query}, metadata)

    assert result["label_disagreements"] == [
        {
            "query_id": query_id,
            "dataset_label": "supported",
            "ai_label": "unsupported",
        }
    ]
    assert any("disagrees with the dataset label" in issue for issue in result["issues"])


def test_ai_grade_disagreement_fails_validation(tmp_path):
    source = "experiments/retrieval/corpus/external/example.md"
    query_id = "Q001"
    query = {
        "id": query_id,
        "scope_source": source,
        "query": "What does the source say?",
        "query_type": "external_conceptual",
        "split": "calibration",
        "fold_b_split": "test",
        "answerable": True,
        "relevant_evidence": [{"evidence": "The source says exactly this.", "grade": 3}],
    }
    metadata = {
        source: {
            "title": "Example source",
            "url": "https://github.com/example/docs/blob/abc/example.md",
            "commit": "a" * 40,
        },
        "__documents__": {
            source: type("Doc", (), {"content": "The source says exactly this."})()
        },
    }
    row = {
        "query_id": query_id,
        "source_title": "Example source",
        "source_url": "https://github.com/example/docs/blob/abc/example.md",
        "source_commit": "a" * 40,
        "source_document": source,
        "query_type": "external_conceptual",
        "split": "calibration",
        "fold_b_split": "test",
        "scope_note": "Pinned source only.",
        "query": "What does the source say?",
        "ai_answerability": "supported",
        "ai_grade": "2",
        "ai_evidence_or_reason": "The source says exactly this.",
        "ai_notes": "Source-grounded grade disagreement for validator regression test.",
        "audit_confidence": "medium",
        "audit_status": "audited",
        "audit_method": "AI source-grounded review",
        "auditor": "GPT-6 (AI; not a human reviewer)",
    }
    path = tmp_path / "ai_review.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    result = validate_ai_review_file(path, {query_id: query}, metadata)

    assert result["grade_disagreements"] == [
        {"query_id": query_id, "dataset_grade": 3, "ai_grade": 2}
    ]
    assert any("disagrees with the dataset grade" in issue for issue in result["issues"])