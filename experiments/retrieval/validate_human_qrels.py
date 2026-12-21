"""Validate independent human relevance reviews for evaluation dataset v4.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.validate_human_qrels
    .venv/bin/python -m experiments.retrieval.validate_human_qrels --require-complete

The two reviewer files are intentionally blinded: they contain the query and
the pinned source reference, but not the model's provisional answerability or
evidence. Each reviewer completes their own file independently.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from experiments.retrieval.run_retrieval_evaluation import load_documents

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "experiments/retrieval/evaluation_dataset_v4.json"
REVIEWER_1_PATH = ROOT / "experiments/retrieval/corpus/HUMAN_QREL_REVIEWER_1.csv"
REVIEWER_2_PATH = ROOT / "experiments/retrieval/corpus/HUMAN_QREL_REVIEWER_2.csv"
ALLOWED_ANSWERS = {"supported", "unsupported", "partial"}
ALLOWED_STATUSES = {"pending", "reviewed", "needs_adjudication"}
EVIDENCE_SEPARATOR = "\n---\n"


def load_external_context() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if dataset.get("version") != "4.0.0":
        raise ValueError("Human qrel review currently expects evaluation dataset v4")
    metadata = dataset["document_metadata"]
    queries = {
        item["id"]: item
        for item in dataset["queries"]
        if item.get("scope_source")
    }
    documents = load_documents(dataset["documents"])
    return dataset, queries, {**metadata, "__documents__": documents}


def validate_review_file(
    path: Path,
    expected_queries: dict[str, Any],
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Validate one blinded reviewer file and return completion statistics."""

    required_columns = {
        "query_id",
        "source_title",
        "source_url",
        "source_commit",
        "source_document",
        "query_type",
        "split",
        "fold_b_split",
        "scope_note",
        "query",
        "reviewer_answerability",
        "reviewer_grade",
        "reviewer_evidence_or_reason",
        "reviewer_notes",
        "reviewer_id",
        "review_status",
    }
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{path.name}: missing columns: {', '.join(sorted(missing_columns))}"
            )
        rows = list(reader)

    issues: list[str] = []
    seen: set[str] = set()
    reviewed = 0
    pending = 0
    needs_adjudication = 0
    rows_by_id: dict[str, dict[str, str]] = {}
    reviewer_ids: set[str] = set()
    documents = source_metadata["__documents__"]

    for line_number, row in enumerate(rows, start=2):
        query_id = row["query_id"].strip()
        if not query_id:
            issues.append(f"line {line_number}: blank query_id")
            continue
        if query_id in seen:
            issues.append(f"line {line_number}: duplicate query_id {query_id}")
            continue
        seen.add(query_id)
        rows_by_id[query_id] = row
        expected = expected_queries.get(query_id)
        if expected is None:
            issues.append(f"line {line_number}: unknown query_id {query_id}")
            continue

        source = expected["scope_source"]
        meta = source_metadata[source]
        expected_static = {
            "source_title": meta["title"],
            "source_url": meta["url"],
            "source_commit": meta["commit"],
            "source_document": source,
            "query_type": expected["query_type"],
            "split": expected["split"],
            "fold_b_split": expected["fold_b_split"],
            "query": expected["query"],
        }
        for column, expected_value in expected_static.items():
            if row[column].strip() != str(expected_value):
                issues.append(
                    f"{query_id}: {column} changed; expected {expected_value!r}"
                )

        status = row["review_status"].strip().lower()
        answerability = row["reviewer_answerability"].strip().lower()
        grade_text = row["reviewer_grade"].strip()
        evidence_or_reason = row["reviewer_evidence_or_reason"].strip()
        notes = row["reviewer_notes"].strip()
        reviewer_id = row["reviewer_id"].strip()

        if status not in ALLOWED_STATUSES:
            issues.append(f"{query_id}: invalid review_status {status!r}")
            continue
        if answerability and answerability not in ALLOWED_ANSWERS:
            issues.append(f"{query_id}: invalid reviewer_answerability {answerability!r}")
        grade: int | None = None
        if grade_text:
            try:
                grade = int(grade_text)
            except ValueError:
                issues.append(f"{query_id}: reviewer_grade must be an integer 0-3")
            else:
                if grade not in (0, 1, 2, 3):
                    issues.append(f"{query_id}: reviewer_grade must be in 0, 1, 2, 3")

        if status == "pending":
            pending += 1
            continue
        if reviewer_id:
            reviewer_ids.add(reviewer_id)
        else:
            issues.append(f"{query_id}: non-pending review requires reviewer_id")
        if status == "needs_adjudication":
            needs_adjudication += 1
            if not notes:
                issues.append(f"{query_id}: needs_adjudication requires reviewer_notes")
            continue

        reviewed += 1
        if answerability not in ALLOWED_ANSWERS:
            issues.append(f"{query_id}: reviewed row requires reviewer_answerability")
        if grade is None:
            issues.append(f"{query_id}: reviewed row requires reviewer_grade")
        if not evidence_or_reason:
            issues.append(f"{query_id}: reviewed row requires evidence or an unsupported reason")

        if answerability == "supported" and grade not in (2, 3):
            issues.append(f"{query_id}: supported should have evidence grade 2 or 3")
        elif answerability == "partial" and grade not in (1, 2):
            issues.append(f"{query_id}: partial should have evidence grade 1 or 2")
        elif answerability == "unsupported" and grade != 0:
            issues.append(f"{query_id}: unsupported should have evidence grade 0")

        if answerability in {"supported", "partial"} and evidence_or_reason:
            evidence_parts = [
                part.strip()
                for part in evidence_or_reason.split(EVIDENCE_SEPARATOR)
                if part.strip()
            ]
            source_text = documents[source].content
            for part_index, evidence in enumerate(evidence_parts, start=1):
                if evidence not in source_text:
                    issues.append(
                        f"{query_id}: evidence item {part_index} is not an exact span "
                        f"in normalized {Path(source).name}"
                )

    if len(reviewer_ids) > 1:
        issues.append(
            "reviewer_id must identify one reviewer consistently within a worksheet"
        )

    missing = set(expected_queries) - seen
    for query_id in sorted(missing):
        issues.append(f"missing query_id {query_id}")
    return {
        "path": path,
        "rows": rows_by_id,
        "issues": issues,
        "reviewed": reviewed,
        "pending": pending,
        "needs_adjudication": needs_adjudication,
        "reviewer_ids": sorted(reviewer_ids),
        "expected": len(expected_queries),
    }


def validate_reviewer_independence(
    reviewer_1: dict[str, Any], reviewer_2: dict[str, Any]
) -> list[str]:
    """Require attributable, distinct identities before claiming dual review."""

    issues: list[str] = []
    first_ids = reviewer_1.get("reviewer_ids", [])
    second_ids = reviewer_2.get("reviewer_ids", [])
    if len(first_ids) != 1:
        issues.append("Reviewer 1 worksheet must identify exactly one reviewer_id")
    if len(second_ids) != 1:
        issues.append("Reviewer 2 worksheet must identify exactly one reviewer_id")
    if len(first_ids) == 1 and len(second_ids) == 1 and first_ids[0] == second_ids[0]:
        issues.append("Reviewer 1 and Reviewer 2 must have distinct reviewer_id values")
    return issues


def compare_reviews(
    reviewer_1: dict[str, Any], reviewer_2: dict[str, Any]
) -> list[dict[str, str]]:
    disagreements = []
    common_ids = set(reviewer_1["rows"]) & set(reviewer_2["rows"])
    for query_id in sorted(common_ids):
        first = reviewer_1["rows"][query_id]
        second = reviewer_2["rows"][query_id]
        answer_1 = first["reviewer_answerability"].strip().lower()
        answer_2 = second["reviewer_answerability"].strip().lower()
        grade_1 = first["reviewer_grade"].strip()
        grade_2 = second["reviewer_grade"].strip()
        fields = []
        if answer_1 and answer_2 and answer_1 != answer_2:
            fields.append("answerability")
        if grade_1 and grade_2 and grade_1 != grade_2:
            fields.append("grade")
        if (
            first["review_status"].strip() == "needs_adjudication"
            or second["review_status"].strip() == "needs_adjudication"
        ):
            fields.append("reviewer-flagged")
        if fields:
            disagreements.append({"query_id": query_id, "fields": ", ".join(fields)})
    return disagreements


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer-1", type=Path, default=REVIEWER_1_PATH)
    parser.add_argument("--reviewer-2", type=Path, default=REVIEWER_2_PATH)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="return a non-zero exit code while any row is pending, flagged, or disputed",
    )
    args = parser.parse_args()

    _, expected_queries, metadata = load_external_context()
    first = validate_review_file(args.reviewer_1, expected_queries, metadata)
    second = validate_review_file(args.reviewer_2, expected_queries, metadata)
    print(f"Dataset: v4 | external questions: {len(expected_queries)}")
    for label, result in (("Reviewer 1", first), ("Reviewer 2", second)):
        print(
            f"{label}: reviewed={result['reviewed']}, pending={result['pending']}, "
            f"needs_adjudication={result['needs_adjudication']}, "
            f"validation_issues={len(result['issues'])}"
        )
        for issue in result["issues"]:
            print(f"  ERROR: {issue}")

    disagreements = compare_reviews(first, second)
    print(f"Disagreements / flagged rows: {len(disagreements)}")
    for item in disagreements:
        print(f"  {item['query_id']}: {item['fields']}")

    incomplete = any(
        result["pending"] or result["needs_adjudication"]
        for result in (first, second)
    )
    invalid = bool(first["issues"] or second["issues"])
    independence_issues = (
        validate_reviewer_independence(first, second)
        if args.require_complete
        else []
    )
    for issue in independence_issues:
        print(f"  ERROR: {issue}")
    if args.require_complete and (
        incomplete or invalid or disagreements or independence_issues
    ):
        return 1
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())