"""Validate the AI-only source audit for evaluation dataset v4.

This validates coverage, pinned-source metadata, label/grade consistency, and
exact supported-evidence spans. It cannot prove semantic correctness or provide
human inter-annotator agreement.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from experiments.retrieval.validate_human_qrels import load_external_context

ROOT = Path(__file__).resolve().parents[2]
AI_REVIEW_PATH = ROOT / "experiments/retrieval/corpus/AI_QREL_REVIEW.csv"
ALLOWED_ANSWERS = {"supported", "unsupported", "partial"}
EVIDENCE_SEPARATOR = "\n---\n"


def validate_ai_review_file(
    path: Path,
    expected_queries: dict[str, Any],
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    required_columns = {
        "query_id", "source_title", "source_url", "source_commit",
        "source_document", "query_type", "split", "fold_b_split",
        "scope_note", "query", "ai_answerability", "ai_grade",
        "ai_evidence_or_reason", "ai_notes", "audit_confidence",
        "audit_status", "audit_method", "auditor",
    }
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required_columns - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        rows = list(reader)

    issues: list[str] = []
    rows_by_id: dict[str, dict[str, str]] = {}
    documents = source_metadata["__documents__"]
    reviewed = 0
    for line, row in enumerate(rows, start=2):
        query_id = row["query_id"].strip()
        if not query_id:
            issues.append(f"line {line}: blank query_id")
            continue
        if query_id in rows_by_id:
            issues.append(f"line {line}: duplicate query_id {query_id}")
            continue
        rows_by_id[query_id] = row
        query = expected_queries.get(query_id)
        if query is None:
            issues.append(f"{query_id}: unknown query_id")
            continue
        source = query["scope_source"]
        meta = source_metadata[source]
        expected_values = {
            "source_title": meta["title"],
            "source_url": meta["url"],
            "source_commit": meta["commit"],
            "source_document": source,
            "query_type": query["query_type"],
            "split": query["split"],
            "fold_b_split": query["fold_b_split"],
            "query": query["query"],
        }
        for column, expected in expected_values.items():
            if row[column].strip() != str(expected):
                issues.append(f"{query_id}: {column} does not match dataset/source metadata")

        answerability = row["ai_answerability"].strip().lower()
        grade_text = row["ai_grade"].strip()
        evidence = row["ai_evidence_or_reason"].strip()
        if row["audit_status"].strip() != "audited":
            issues.append(f"{query_id}: audit_status must be audited")
        if "AI" not in row["auditor"] or "human" not in row["auditor"].lower():
            issues.append(f"{query_id}: auditor must disclose AI and non-human status")
        if answerability not in ALLOWED_ANSWERS:
            issues.append(f"{query_id}: invalid ai_answerability {answerability!r}")
        try:
            grade = int(grade_text)
        except ValueError:
            grade = -1
            issues.append(f"{query_id}: ai_grade must be an integer 0-3")
        if grade not in (0, 1, 2, 3):
            issues.append(f"{query_id}: ai_grade must be 0, 1, 2, or 3")
        if not evidence:
            issues.append(f"{query_id}: ai_evidence_or_reason is required")
        if answerability == "supported" and grade not in (2, 3):
            issues.append(f"{query_id}: supported requires grade 2 or 3")
        elif answerability == "partial" and grade not in (1, 2):
            issues.append(f"{query_id}: partial requires grade 1 or 2")
        elif answerability == "unsupported" and grade != 0:
            issues.append(f"{query_id}: unsupported requires grade 0")

        if answerability in {"supported", "partial"} and evidence:
            source_text = documents[source].content
            for part_index, quote in enumerate(evidence.split(EVIDENCE_SEPARATOR), start=1):
                quote = quote.strip()
                if quote and quote not in source_text:
                    issues.append(
                        f"{query_id}: evidence item {part_index} is not an exact "
                        f"span in {Path(source).name}"
                    )
        reviewed += 1

    for missing_id in sorted(set(expected_queries) - set(rows_by_id)):
        issues.append(f"missing query_id {missing_id}")
    return {
        "rows": rows_by_id,
        "issues": issues,
        "reviewed": reviewed,
        "expected": len(expected_queries),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=AI_REVIEW_PATH)
    args = parser.parse_args()
    dataset, queries, metadata = load_external_context()
    result = validate_ai_review_file(args.review, queries, metadata)
    supported = sum(
        row["ai_answerability"] == "supported"
        for row in result["rows"].values()
    )
    unsupported = sum(
        row["ai_answerability"] == "unsupported"
        for row in result["rows"].values()
    )
    disagreements = []
    for query_id, row in result["rows"].items():
        provisional = "supported" if queries[query_id]["answerable"] else "unsupported"
        actual = row["ai_answerability"].strip().lower()
        if provisional != actual:
            disagreements.append((query_id, provisional, actual))

    print(f"Dataset: v{dataset['version']} | expected external questions: {result['expected']}")
    print(f"Audited rows: {result['reviewed']}/{result['expected']}")
    print(f"AI judgments: supported={supported}, unsupported={unsupported}")
    print(f"AI vs provisional qrel disagreements: {len(disagreements)}")
    for query_id, provisional, actual in disagreements:
        print(f"  {query_id}: provisional={provisional}, AI={actual}")
    print(f"Validation issues: {len(result['issues'])}")
    for issue in result["issues"]:
        print(f"  ERROR: {issue}")
    return 1 if result["issues"] or result["reviewed"] != result["expected"] else 0


if __name__ == "__main__":
    raise SystemExit(main())