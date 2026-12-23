"""Validate blinded question-answerability reviews and report reviewer agreement.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.validate_human_answerability_reviews
    .venv/bin/python -m experiments.retrieval.validate_human_answerability_reviews --require-complete

This tool never changes the evaluation dataset or either source worksheet.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.retrieval.qrel_dataset import ROOT, load_external_context
from experiments.retrieval.summarize_human_qrel_agreement import cohen_kappa

REVIEWER_1_PATH = ROOT / "experiments/retrieval/corpus/HUMAN_ANSWERABILITY_REVIEWER_1.csv"
REVIEWER_2_PATH = ROOT / "experiments/retrieval/corpus/HUMAN_ANSWERABILITY_REVIEWER_2.csv"
DEFAULT_JSON = ROOT / "experiments/retrieval/corpus/HUMAN_ANSWERABILITY_AGREEMENT.json"
DEFAULT_MARKDOWN = ROOT / "experiments/retrieval/corpus/HUMAN_ANSWERABILITY_AGREEMENT.md"
DEFAULT_QUEUE = ROOT / "experiments/retrieval/corpus/HUMAN_ANSWERABILITY_ADJUDICATION_QUEUE.csv"

VERDICTS = ("sufficient", "insufficient", "conflicting", "ambiguous")
STATUSES = {"pending", "reviewed", "needs_adjudication"}
CONFIDENCE_LEVELS = {"high", "medium", "low"}
SEPARATOR = "\n---\n"
REVIEW_CORPUS_COMMIT = "e149afef30cc4d6371ed5dca363646b81cd16ddd"


def _split_values(value: str) -> list[str]:
    return [part.strip() for part in value.split(SEPARATOR) if part.strip()]


def validate_answerability_review_file(
    path: Path,
    expected_queries: dict[str, Any],
    source_metadata: dict[str, Any],
    document_paths: list[str],
) -> dict[str, Any]:
    """Validate one worksheet, including frozen metadata and exact quote spans."""

    required_columns = {
        "question_id", "question", "query_type", "origin_source_path",
        "origin_source_title", "origin_source_url", "origin_repository",
        "origin_source_commit", "origin_source_license", "review_corpus_scope",
        "review_corpus_commit", "reviewer_id", "review_verdict",
        "evidence_source_path", "evidence_locator", "exact_evidence_quote",
        "rationale", "confidence", "reviewer_notes", "review_status",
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
    rows_by_id: dict[str, dict[str, str]] = {}
    seen: set[str] = set()
    reviewer_ids: set[str] = set()
    reviewed = pending = flagged = 0
    documents = source_metadata["__documents__"]
    allowed_documents = set(document_paths)
    expected_scope = f"all {len(document_paths)} documents listed in evaluation_dataset_v4.json"

    for line_number, row in enumerate(rows, start=2):
        question_id = row["question_id"].strip()
        if not question_id:
            issues.append(f"line {line_number}: blank question_id")
            continue
        if question_id in seen:
            issues.append(f"line {line_number}: duplicate question_id {question_id}")
            continue
        seen.add(question_id)
        rows_by_id[question_id] = row
        expected = expected_queries.get(question_id)
        if expected is None:
            issues.append(f"line {line_number}: unknown question_id {question_id}")
            continue

        origin = expected["scope_source"]
        origin_metadata = source_metadata[origin]
        expected_static = {
            "question": expected["query"],
            "query_type": expected["query_type"],
            "origin_source_path": origin,
            "origin_source_title": origin_metadata["title"],
            "origin_source_url": origin_metadata["url"],
            "origin_repository": origin_metadata["repository"],
            "origin_source_commit": origin_metadata["commit"],
            "origin_source_license": origin_metadata["license"],
            "review_corpus_scope": expected_scope,
            "review_corpus_commit": REVIEW_CORPUS_COMMIT,
        }
        for column, expected_value in expected_static.items():
            if row[column].strip() != str(expected_value):
                issues.append(
                    f"{question_id}: {column} changed; expected {expected_value!r}"
                )

        status = row["review_status"].strip().lower()
        verdict = row["review_verdict"].strip().lower()
        reviewer_id = row["reviewer_id"].strip()
        if status not in STATUSES:
            issues.append(f"{question_id}: invalid review_status {status!r}")
            continue

        if reviewer_id:
            reviewer_ids.add(reviewer_id)
        if status == "pending":
            pending += 1
            continue
        if not reviewer_id:
            issues.append(f"{question_id}: non-pending review requires reviewer_id")
        if status == "needs_adjudication":
            flagged += 1
            if not row["reviewer_notes"].strip():
                issues.append(f"{question_id}: needs_adjudication requires reviewer_notes")
            continue

        reviewed += 1
        if verdict not in VERDICTS:
            issues.append(f"{question_id}: reviewed row requires a valid review_verdict")
        if not row["rationale"].strip():
            issues.append(f"{question_id}: reviewed row requires rationale")
        confidence = row["confidence"].strip().lower()
        if confidence not in CONFIDENCE_LEVELS:
            issues.append(f"{question_id}: confidence must be high, medium, or low")

        evidence_paths = _split_values(row["evidence_source_path"])
        locators = _split_values(row["evidence_locator"])
        quotes = _split_values(row["exact_evidence_quote"])
        if not evidence_paths or not locators or not quotes:
            issues.append(
                f"{question_id}: reviewed row requires evidence paths, locators, and exact quotes"
            )
            continue
        if not (len(evidence_paths) == len(locators) == len(quotes)):
            issues.append(
                f"{question_id}: evidence paths, locators, and quotes must have matching item counts"
            )
            continue
        if verdict == "conflicting" and len(quotes) < 2:
            issues.append(
                f"{question_id}: conflicting verdict requires at least two exact evidence quotes"
            )
        for item_index, (source_path, _locator, quote) in enumerate(
            zip(evidence_paths, locators, quotes, strict=True), start=1
        ):
            if source_path not in allowed_documents:
                issues.append(
                    f"{question_id}: evidence item {item_index} references a path outside the frozen corpus"
                )
                continue
            source_text = documents[source_path].content
            if quote not in source_text:
                issues.append(
                    f"{question_id}: evidence item {item_index} quote is not an exact span in {Path(source_path).name}"
                )

    if len(reviewer_ids) > 1:
        issues.append("reviewer_id must identify one reviewer consistently within a worksheet")
    missing_ids = set(expected_queries) - seen
    for question_id in sorted(missing_ids):
        issues.append(f"missing question_id {question_id}")

    return {
        "path": path,
        "rows": rows_by_id,
        "issues": issues,
        "reviewed": reviewed,
        "pending": pending,
        "needs_adjudication": flagged,
        "reviewer_ids": sorted(reviewer_ids),
        "expected": len(expected_queries),
    }


def validate_reviewer_independence(
    reviewer_1: dict[str, Any], reviewer_2: dict[str, Any]
) -> list[str]:
    """Require one attributable and distinct reviewer identity per worksheet."""

    first = reviewer_1["reviewer_ids"]
    second = reviewer_2["reviewer_ids"]
    issues = []
    if len(first) != 1:
        issues.append("Reviewer 1 worksheet must identify exactly one reviewer_id")
    if len(second) != 1:
        issues.append("Reviewer 2 worksheet must identify exactly one reviewer_id")
    if len(first) == 1 and len(second) == 1 and first[0] == second[0]:
        issues.append("Reviewer 1 and Reviewer 2 must have distinct reviewer_id values")
    return issues


def build_answerability_agreement(
    reviewer_1: dict[str, Any],
    reviewer_2: dict[str, Any],
    *,
    dataset_version: str,
) -> dict[str, Any]:
    """Summarize dual-reviewed verdicts and produce a third-reviewer queue."""

    identity_issues = validate_reviewer_independence(reviewer_1, reviewer_2)
    issues = [f"Reviewer 1: {item}" for item in reviewer_1["issues"]]
    issues += [f"Reviewer 2: {item}" for item in reviewer_2["issues"]]
    all_ids = sorted(set(reviewer_1["rows"]) | set(reviewer_2["rows"]))
    ratings_a: list[str] = []
    ratings_b: list[str] = []
    aligned: list[str] = []
    disputed: list[str] = []
    pending: list[str] = []
    flagged: list[str] = []
    low_confidence: list[str] = []
    queue: list[dict[str, str]] = []
    id_1 = reviewer_1["reviewer_ids"][0] if len(reviewer_1["reviewer_ids"]) == 1 else ""
    id_2 = reviewer_2["reviewer_ids"][0] if len(reviewer_2["reviewer_ids"]) == 1 else ""

    for question_id in all_ids:
        first = reviewer_1["rows"].get(question_id)
        second = reviewer_2["rows"].get(question_id)
        status_1 = first.get("review_status", "missing").strip().lower() if first else "missing"
        status_2 = second.get("review_status", "missing").strip().lower() if second else "missing"
        if "needs_adjudication" in {status_1, status_2}:
            flagged.append(question_id)
        if status_1 in {"pending", "missing"} or status_2 in {"pending", "missing"}:
            pending.append(question_id)

        if status_1 == "reviewed" and status_2 == "reviewed":
            verdict_1 = first["review_verdict"].strip().lower()
            verdict_2 = second["review_verdict"].strip().lower()
            low_confidence_row = (
                first["confidence"].strip().lower() == "low"
                or second["confidence"].strip().lower() == "low"
            )
            if low_confidence_row:
                low_confidence.append(question_id)
            if verdict_1 in VERDICTS and verdict_2 in VERDICTS:
                ratings_a.append(verdict_1)
                ratings_b.append(verdict_2)
                if verdict_1 == verdict_2 and question_id not in flagged:
                    aligned.append(question_id)
                if verdict_1 != verdict_2:
                    disputed.append(question_id)
                if verdict_1 != verdict_2 or question_id in flagged or low_confidence_row:
                    queue.append(_queue_row(question_id, first, second, id_1, id_2))
            else:
                issues.append(f"{question_id}: invalid dual-reviewed verdict excluded from agreement")
        elif question_id in flagged:
            queue.append(_queue_row(question_id, first or {}, second or {}, id_1, id_2))

    identity_blockers = [
        issue for issue in identity_issues
        if "must identify exactly one reviewer_id" in issue
    ]
    identity_conflicts = [issue for issue in identity_issues if issue not in identity_blockers]
    valid = not issues and not identity_issues
    agreement = (
        cohen_kappa(ratings_a, ratings_b, VERDICTS)
        if valid
        else None
    )
    confusion = {
        first: {second: 0 for second in VERDICTS}
        for first in VERDICTS
    }
    for first, second in zip(ratings_a, ratings_b, strict=True):
        confusion[first][second] += 1

    return {
        "schema_version": 1,
        "dataset_version": dataset_version,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reviewer_1_id": id_1 or None,
        "reviewer_2_id": id_2 or None,
        "reviewer_identity_issues": identity_issues,
        "reviewer_identity_blockers": identity_blockers,
        "reviewer_identity_conflicts": identity_conflicts,
        "validation_issues": issues,
        "expected_question_count": max(reviewer_1["expected"], reviewer_2["expected"]),
        "reviewed_by_both_count": len(ratings_a),
        "aligned_count": len(aligned),
        "disputed_count": len(disputed),
        "flagged_count": len(flagged),
        "low_confidence_count": len(low_confidence),
        "pending_or_missing_count": len(pending),
        "exact_agreement": (
            len(aligned) / len(ratings_a) if ratings_a and valid else None
        ),
        "cohen_kappa": agreement,
        "confusion_matrix": confusion if valid else None,
        "aligned_question_ids": aligned,
        "disputed_question_ids": disputed,
        "flagged_question_ids": flagged,
        "low_confidence_question_ids": low_confidence,
        "pending_or_missing_question_ids": pending,
        "adjudication_queue": queue,
        "review_status": (
            "invalid" if issues or identity_conflicts
            else "complete" if not pending and not flagged and not low_confidence and not disputed and not identity_issues
            else "in_progress"
        ),
        "guardrail": (
            "Agreement is descriptive and is calculated only for rows marked reviewed "
            "by both distinct reviewers. It does not establish source truth. The "
            "canonical evaluation dataset is never modified; this retrospective review "
            "is not an untouched test set and cannot alone justify gate calibration."
        ),
    }


def _queue_row(
    question_id: str,
    first: dict[str, str],
    second: dict[str, str],
    reviewer_1_id: str,
    reviewer_2_id: str,
) -> dict[str, str]:
    return {
        "question_id": question_id,
        "question": first.get("question", second.get("question", "")),
        "reviewer_1_id": reviewer_1_id,
        "reviewer_1_status": first.get("review_status", "missing"),
        "reviewer_1_verdict": first.get("review_verdict", ""),
        "reviewer_1_confidence": first.get("confidence", ""),
        "reviewer_1_rationale": first.get("rationale", ""),
        "reviewer_1_notes": first.get("reviewer_notes", ""),
        "reviewer_2_id": reviewer_2_id,
        "reviewer_2_status": second.get("review_status", "missing"),
        "reviewer_2_verdict": second.get("review_verdict", ""),
        "reviewer_2_confidence": second.get("confidence", ""),
        "reviewer_2_rationale": second.get("rationale", ""),
        "reviewer_2_notes": second.get("reviewer_notes", ""),
    }


def build_markdown_report(summary: dict[str, Any]) -> str:
    """Render status and agreement without overstating what kappa proves."""

    kappa = summary["cohen_kappa"]
    kappa_text = (
        "not estimable"
        if kappa is None or kappa["observations"] == 0 or kappa["kappa"] is None
        else f"{kappa['kappa']:.3f} (n={kappa['observations']})"
    )
    lines = [
        "# Human answerability review agreement",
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
        f"| Expected questions | {summary['expected_question_count']} |",
        f"| Reviewed by both | {summary['reviewed_by_both_count']} |",
        f"| Aligned verdicts | {summary['aligned_count']} |",
        f"| Disputed verdicts | {summary['disputed_count']} |",
        f"| Reviewer-flagged | {summary['flagged_count']} |",
        f"| Low-confidence rows | {summary['low_confidence_count']} |",
        f"| Pending or missing | {summary['pending_or_missing_count']} |",
        f"| Adjudication queue | {len(summary['adjudication_queue'])} |",
        "",
        "## Inter-reviewer agreement",
        "",
        f"- Exact verdict agreement: {summary['exact_agreement']:.3f}" if summary["exact_agreement"] is not None else "- Exact verdict agreement: not estimable",
        f"- Nominal Cohen's kappa: {kappa_text}",
        "",
        "Kappa uses the four nominal verdicts: sufficient, insufficient, conflicting, and ambiguous. It is calculated only for rows marked reviewed by both reviewers. It does not measure label truth or reviewer correctness.",
        "",
        "## Adjudication",
        "",
    ]
    if summary["adjudication_queue"]:
        lines.extend(["| Question ID | Reviewer 1 | Reviewer 2 |", "|---|---|---|"])
        lines.extend(
            f"| {row['question_id']} | {row['reviewer_1_verdict'] or row['reviewer_1_status']} | {row['reviewer_2_verdict'] or row['reviewer_2_status']} |"
            for row in summary["adjudication_queue"]
        )
    else:
        lines.append("No rows currently qualify for the adjudication queue.")
    if summary["reviewer_identity_blockers"]:
        lines.extend(["", "## Reviewer setup", ""])
        lines.extend(f"- {item}" for item in summary["reviewer_identity_blockers"])
    if summary["reviewer_identity_conflicts"] or summary["validation_issues"]:
        lines.extend(["", "## Validation issues", ""])
        lines.extend(f"- {item}" for item in summary["reviewer_identity_conflicts"] + summary["validation_issues"])
    lines.extend(["", "## Guardrails", "", summary["guardrail"], ""])
    return "\n".join(lines)


def write_adjudication_queue(path: Path, rows: list[dict[str, str]]) -> None:
    """Write disputed or flagged rows without modifying either reviewer file."""

    fieldnames = list(_queue_row("", {}, {}, "", ""))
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
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)

    dataset, expected, metadata = load_external_context()
    first = validate_answerability_review_file(args.reviewer_1, expected, metadata, dataset["documents"])
    second = validate_answerability_review_file(args.reviewer_2, expected, metadata, dataset["documents"])
    summary = build_answerability_agreement(first, second, dataset_version=dataset["version"])

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else ROOT / path

    output_json, output_md, output_queue = map(resolve, (args.output_json, args.output_md, args.adjudication_csv))
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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