"""Summarize blinded human qrel agreement and create an adjudication queue.

This command never updates the canonical evaluation dataset. It reports
agreement only for rows independently marked ``reviewed`` by both reviewers;
pending and reviewer-flagged rows remain unresolved.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.summarize_human_qrel_agreement
    .venv/bin/python -m experiments.retrieval.summarize_human_qrel_agreement --require-complete
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.retrieval.validate_human_qrels import (
    REVIEWER_1_PATH,
    REVIEWER_2_PATH,
    ROOT,
    load_external_context,
    validate_review_file,
    validate_reviewer_independence,
)

ANSWERABILITY_CATEGORIES = ("supported", "partial", "unsupported")
GRADE_CATEGORIES = (0, 1, 2, 3)
DEFAULT_JSON = ROOT / "experiments/retrieval/corpus/HUMAN_QREL_AGREEMENT.json"
DEFAULT_MARKDOWN = ROOT / "experiments/retrieval/corpus/HUMAN_QREL_AGREEMENT.md"
DEFAULT_QUEUE = ROOT / "experiments/retrieval/corpus/HUMAN_QREL_ADJUDICATION_QUEUE.csv"


def cohen_kappa(
    ratings_a: list[str | int],
    ratings_b: list[str | int],
    categories: tuple[str | int, ...],
    *,
    quadratic_weights: bool = False,
) -> dict[str, Any]:
    """Calculate Cohen's kappa, optionally with quadratic ordinal weights."""

    if len(ratings_a) != len(ratings_b):
        raise ValueError("Both reviewer rating lists must have equal length")
    if len(set(categories)) != len(categories) or not categories:
        raise ValueError("categories must be a non-empty sequence of unique values")
    unknown = (set(ratings_a) | set(ratings_b)) - set(categories)
    if unknown:
        raise ValueError(f"Ratings contain unknown categories: {sorted(unknown, key=str)}")

    count = len(ratings_a)
    matrix = {
        first: {second: 0 for second in categories}
        for first in categories
    }
    marginal_a: Counter[str | int] = Counter(ratings_a)
    marginal_b: Counter[str | int] = Counter(ratings_b)
    for first, second in zip(ratings_a, ratings_b, strict=True):
        matrix[first][second] += 1

    if count == 0:
        return {
            "observations": 0,
            "observed_agreement": None,
            "expected_agreement": None,
            "kappa": None,
            "confusion_matrix": matrix,
            "weighted": quadratic_weights,
        }

    def weight(first: str | int, second: str | int) -> float:
        if not quadratic_weights:
            return 1.0 if first == second else 0.0
        first_index = categories.index(first)
        second_index = categories.index(second)
        maximum_distance = len(categories) - 1
        if maximum_distance == 0:
            return 1.0
        distance = abs(first_index - second_index) / maximum_distance
        return 1.0 - distance**2

    observed = sum(
        matrix[first][second] * weight(first, second)
        for first in categories
        for second in categories
    ) / count
    expected = sum(
        (marginal_a[first] / count)
        * (marginal_b[second] / count)
        * weight(first, second)
        for first in categories
        for second in categories
    )
    kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else None
    return {
        "observations": count,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "kappa": kappa,
        "confusion_matrix": matrix,
        "weighted": quadratic_weights,
    }


def _is_reviewed(row: dict[str, str] | None) -> bool:
    return bool(row and row.get("review_status", "").strip().lower() == "reviewed")


def _parse_grade(value: str) -> int | None:
    try:
        grade = int(value.strip())
    except (AttributeError, ValueError):
        return None
    return grade if grade in GRADE_CATEGORIES else None


def build_agreement_summary(
    reviewer_1: dict[str, Any],
    reviewer_2: dict[str, Any],
    *,
    dataset_version: str,
) -> dict[str, Any]:
    """Build pairwise metrics and an adjudication queue without label mutation."""

    identity_issues = validate_reviewer_independence(reviewer_1, reviewer_2)
    identity_blockers = [
        issue
        for issue in identity_issues
        if "must identify exactly one reviewer_id" in issue
    ]
    identity_conflicts = [
        issue for issue in identity_issues if issue not in identity_blockers
    ]
    validation_issues = [
        f"Reviewer 1: {issue}" for issue in reviewer_1["issues"]
    ] + [f"Reviewer 2: {issue}" for issue in reviewer_2["issues"]]
    all_ids = sorted(set(reviewer_1["rows"]) | set(reviewer_2["rows"]))
    paired_answers_a: list[str] = []
    paired_answers_b: list[str] = []
    paired_grades_a: list[int] = []
    paired_grades_b: list[int] = []
    aligned_ids: list[str] = []
    disputed_ids: list[str] = []
    flagged_ids: list[str] = []
    pending_ids: list[str] = []
    adjudication_rows: list[dict[str, str]] = []

    first_id = reviewer_1["reviewer_ids"][0] if len(reviewer_1["reviewer_ids"]) == 1 else ""
    second_id = reviewer_2["reviewer_ids"][0] if len(reviewer_2["reviewer_ids"]) == 1 else ""

    for query_id in all_ids:
        first = reviewer_1["rows"].get(query_id)
        second = reviewer_2["rows"].get(query_id)
        first_status = first.get("review_status", "missing").strip().lower() if first else "missing"
        second_status = second.get("review_status", "missing").strip().lower() if second else "missing"
        flagged = "needs_adjudication" in {first_status, second_status}
        pending = "pending" in {first_status, second_status} or "missing" in {first_status, second_status}

        if pending and not flagged:
            pending_ids.append(query_id)
        if flagged:
            flagged_ids.append(query_id)

        if _is_reviewed(first) and _is_reviewed(second):
            answer_a = first["reviewer_answerability"].strip().lower()
            answer_b = second["reviewer_answerability"].strip().lower()
            grade_a = _parse_grade(first["reviewer_grade"])
            grade_b = _parse_grade(second["reviewer_grade"])
            valid_ratings = (
                answer_a in ANSWERABILITY_CATEGORIES
                and answer_b in ANSWERABILITY_CATEGORIES
                and grade_a is not None
                and grade_b is not None
            )
            if valid_ratings:
                paired_answers_a.append(answer_a)
                paired_answers_b.append(answer_b)
                assert grade_a is not None and grade_b is not None
                paired_grades_a.append(grade_a)
                paired_grades_b.append(grade_b)
            else:
                validation_issues.append(
                    f"{query_id}: invalid reviewer rating pair excluded from agreement metrics"
                )
            if valid_ratings and answer_a == answer_b and grade_a == grade_b and not flagged:
                aligned_ids.append(query_id)
            else:
                disputed_ids.append(query_id)
                adjudication_rows.append(
                    _adjudication_row(
                        query_id,
                        first,
                        second,
                        reviewer_1_id=first_id,
                        reviewer_2_id=second_id,
                        reason=_dispute_reason(first, second, flagged=flagged),
                    )
                )
        elif flagged:
            adjudication_rows.append(
                _adjudication_row(
                    query_id,
                    first,
                    second,
                    reviewer_1_id=first_id,
                    reviewer_2_id=second_id,
                    reason="reviewer_flagged_or_incomplete_annotation",
                )
            )

    valid_pair = not validation_issues and not identity_issues
    answerability_metrics = (
        cohen_kappa(
            paired_answers_a,
            paired_answers_b,
            ANSWERABILITY_CATEGORIES,
        )
        if valid_pair
        else None
    )
    grade_metrics = (
        cohen_kappa(
            paired_grades_a,
            paired_grades_b,
            GRADE_CATEGORIES,
            quadratic_weights=True,
        )
        if valid_pair
        else None
    )

    return {
        "schema_version": 1,
        "dataset_version": dataset_version,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reviewer_1_id": first_id or None,
        "reviewer_2_id": second_id or None,
        "reviewer_identity_issues": identity_issues,
        "reviewer_identity_blockers": identity_blockers,
        "reviewer_identity_conflicts": identity_conflicts,
        "validation_issues": validation_issues,
        "expected_query_count": max(reviewer_1["expected"], reviewer_2["expected"]),
        "reviewed_by_both_count": len(paired_answers_a),
        "aligned_count": len(aligned_ids),
        "disputed_count": len(disputed_ids),
        "flagged_count": len(flagged_ids),
        "pending_or_missing_count": len(pending_ids),
        "answerability_agreement": answerability_metrics,
        "grade_agreement_quadratic_weighted": grade_metrics,
        "aligned_query_ids": aligned_ids,
        "disputed_query_ids": disputed_ids,
        "flagged_query_ids": flagged_ids,
        "pending_or_missing_query_ids": pending_ids,
        "adjudication_queue": adjudication_rows,
        "review_status": (
            "invalid"
            if validation_issues or identity_conflicts
            else "complete"
            if not identity_issues
            and not pending_ids
            and not flagged_ids
            and not disputed_ids
            else "in_progress"
        ),
        "guardrail": (
            "Agreement statistics are descriptive and apply only to rows reviewed "
            "by both distinct reviewers. They do not establish label truth. "
            "The canonical dataset is not modified; adjudication and a separate "
            "untouched test set are still required before gate calibration."
        ),
    }


def _dispute_reason(
    first: dict[str, str],
    second: dict[str, str],
    *,
    flagged: bool,
) -> str:
    reasons = []
    if first["reviewer_answerability"].strip().lower() != second["reviewer_answerability"].strip().lower():
        reasons.append("answerability_disagreement")
    if first["reviewer_grade"].strip() != second["reviewer_grade"].strip():
        reasons.append("grade_disagreement")
    if flagged:
        reasons.append("reviewer_flagged")
    return ";".join(reasons) or "manual_adjudication_requested"


def _adjudication_row(
    query_id: str,
    first: dict[str, str] | None,
    second: dict[str, str] | None,
    *,
    reviewer_1_id: str,
    reviewer_2_id: str,
    reason: str,
) -> dict[str, str]:
    first = first or {}
    second = second or {}
    return {
        "query_id": query_id,
        "source_document": first.get("source_document", second.get("source_document", "")),
        "source_url": first.get("source_url", second.get("source_url", "")),
        "query": first.get("query", second.get("query", "")),
        "reason": reason,
        "reviewer_1_id": reviewer_1_id,
        "reviewer_1_status": first.get("review_status", "missing"),
        "reviewer_1_answerability": first.get("reviewer_answerability", ""),
        "reviewer_1_grade": first.get("reviewer_grade", ""),
        "reviewer_1_evidence_or_reason": first.get("reviewer_evidence_or_reason", ""),
        "reviewer_1_notes": first.get("reviewer_notes", ""),
        "reviewer_2_id": reviewer_2_id,
        "reviewer_2_status": second.get("review_status", "missing"),
        "reviewer_2_answerability": second.get("reviewer_answerability", ""),
        "reviewer_2_grade": second.get("reviewer_grade", ""),
        "reviewer_2_evidence_or_reason": second.get("reviewer_evidence_or_reason", ""),
        "reviewer_2_notes": second.get("reviewer_notes", ""),
    }


def _format_kappa(metrics: dict[str, Any] | None) -> str:
    if metrics is None or metrics["observations"] == 0 or metrics["kappa"] is None:
        return "not estimable"
    return f"{metrics['kappa']:.3f} (n={metrics['observations']})"


def build_markdown_report(summary: dict[str, Any]) -> str:
    """Render a compact report with explicit limits on interpretation."""

    lines = [
        "# Human qrel review agreement",
        "",
        f"- Dataset version: {summary['dataset_version']}",
        f"- Generated (UTC): {summary['generated_at_utc']}",
        f"- Review status: **{summary['review_status']}**",
        f"- Reviewer IDs: {summary['reviewer_1_id'] or 'not set'} / {summary['reviewer_2_id'] or 'not set'}",
        "",
        "## Coverage",
        "",
        "| Measure | Count |",
        "|---|---:|",
        f"| Expected questions | {summary['expected_query_count']} |",
        f"| Reviewed by both | {summary['reviewed_by_both_count']} |",
        f"| Aligned | {summary['aligned_count']} |",
        f"| Disputed | {summary['disputed_count']} |",
        f"| Reviewer-flagged | {summary['flagged_count']} |",
        f"| Pending or missing | {summary['pending_or_missing_count']} |",
        f"| Adjudication queue | {len(summary['adjudication_queue'])} |",
        "",
        "## Inter-reviewer agreement",
        "",
        f"- Answerability (nominal Cohen's kappa): {_format_kappa(summary['answerability_agreement'])}",
        f"- Evidence grade (quadratic-weighted Cohen's kappa): {_format_kappa(summary['grade_agreement_quadratic_weighted'])}",
        "",
        (
            "Kappa is calculated only for rows marked `reviewed` by both reviewers. "
            "A kappa value is not a measure of source truth or reviewer correctness. "
            "Low sample counts and label prevalence can materially affect interpretation."
        ),
        "",
        "## Adjudication",
        "",
    ]
    if summary["adjudication_queue"]:
        lines.extend(
            [
                "The following query IDs need adjudication:",
                "",
                "| Query ID | Reason |",
                "|---|---|",
            ]
        )
        lines.extend(
            f"| {row['query_id']} | {row['reason']} |"
            for row in summary["adjudication_queue"]
        )
    else:
        lines.append("No rows currently qualify for the adjudication queue.")

    if summary["reviewer_identity_blockers"]:
        lines.extend(["", "## Reviewer setup", ""])
        lines.extend(
            f"- {issue}" for issue in summary["reviewer_identity_blockers"]
        )

    if summary["reviewer_identity_conflicts"] or summary["validation_issues"]:
        lines.extend(["", "## Validation issues", ""])
        lines.extend(
            f"- {issue}"
            for issue in summary["reviewer_identity_conflicts"]
            + summary["validation_issues"]
        )

    lines.extend(
        [
            "",
            "## Guardrails",
            "",
            summary["guardrail"],
            "",
            (
                "The report does not merge reviewer labels into `evaluation_dataset_v4.json`. "
                "After adjudication, record resolved labels and rationale in a separate "
                "adjudication log, then create a new untouched test split before any "
                "runtime evidence-gate calibration."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_adjudication_queue(path: Path, rows: list[dict[str, str]]) -> None:
    """Write the current disputed/flagged rows as a third-reviewer worksheet."""

    fieldnames = [
        "query_id", "source_document", "source_url", "query", "reason",
        "reviewer_1_id", "reviewer_1_status", "reviewer_1_answerability",
        "reviewer_1_grade", "reviewer_1_evidence_or_reason", "reviewer_1_notes",
        "reviewer_2_id", "reviewer_2_status", "reviewer_2_answerability",
        "reviewer_2_grade", "reviewer_2_evidence_or_reason", "reviewer_2_notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer-1", type=Path, default=REVIEWER_1_PATH)
    parser.add_argument("--reviewer-2", type=Path, default=REVIEWER_2_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--adjudication-csv", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="exit non-zero until all rows are dual-reviewed and all disputes/flags are resolved",
    )
    args = parser.parse_args(argv)

    dataset, expected_queries, metadata = load_external_context()
    first = validate_review_file(args.reviewer_1, expected_queries, metadata)
    second = validate_review_file(args.reviewer_2, expected_queries, metadata)
    summary = build_agreement_summary(
        first,
        second,
        dataset_version=dataset["version"],
    )

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else ROOT / path

    output_json = resolve(args.output_json)
    output_md = resolve(args.output_md)
    output_queue = resolve(args.adjudication_csv)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    output_md.write_text(build_markdown_report(summary), encoding="utf-8")
    write_adjudication_queue(output_queue, summary["adjudication_queue"])

    print(build_markdown_report(summary))
    print(f"JSON report: {output_json}")
    print(f"Markdown report: {output_md}")
    print(f"Adjudication queue: {output_queue}")
    if args.require_complete and summary["review_status"] != "complete":
        return 1
    return 1 if summary["review_status"] == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())