"""Combine completed Ragas reports without mixing metric denominators."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_JSON = Path("experiments/evaluation/ragas/runs/unified_evaluation_report.json")
DEFAULT_MARKDOWN = Path("experiments/evaluation/ragas/runs/unified_evaluation_report.md")
METRIC_NAMES = (
    "faithfulness",
    "context_precision",
    "context_recall",
    "answer_relevancy",
    "answer_correctness",
)


def load_report(path: Path, *, expected_schema: str) -> dict[str, Any]:
    """Load one existing metric report and check its declared schema."""

    if not path.is_file():
        raise FileNotFoundError(f"Metric report does not exist: {path}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Metric report is not valid JSON: {path}") from exc
    if not isinstance(report, dict) or report.get("schema_version") != expected_schema:
        raise ValueError(
            f"Unsupported metric report schema in {path}; expected {expected_schema}"
        )
    return report


def _non_negative_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _score_summary(
    *,
    metric_name: str,
    summary: dict[str, Any],
    result_id_key: str,
    default_sample_count: int | None = None,
) -> dict[str, Any]:
    """Normalize a metric summary and validate counts against its case rows."""

    results = summary.get("results", [])
    if not isinstance(results, list):
        raise TypeError(f"{metric_name}.results must be a list")
    sample_count = _non_negative_int(
        summary.get("sample_count", default_sample_count if default_sample_count is not None else len(results)),
        field=f"{metric_name}.sample_count",
    )
    scored_count = _non_negative_int(summary.get("scored_count", 0), field=f"{metric_name}.scored_count")
    error_count = _non_negative_int(summary.get("error_count", 0), field=f"{metric_name}.error_count")
    invalid_score_count = _non_negative_int(
        summary.get("invalid_score_count", 0),
        field=f"{metric_name}.invalid_score_count",
    )
    no_context_count = _non_negative_int(
        summary.get("no_retrieved_context_count", 0),
        field=f"{metric_name}.no_retrieved_context_count",
    )
    if len(results) != sample_count:
        raise ValueError(
            f"{metric_name}.results has {len(results)} rows but sample_count is {sample_count}"
        )
    if scored_count + error_count + invalid_score_count + no_context_count != sample_count:
        raise ValueError(f"{metric_name} status counts do not equal sample_count")

    seen: set[str] = set()
    normalized_results: list[dict[str, Any]] = []
    observed_statuses: Counter[str] = Counter()
    for index, row in enumerate(results):
        if not isinstance(row, dict):
            raise TypeError(f"{metric_name}.results[{index}] must be an object")
        identifier = row.get(result_id_key)
        status = row.get("status")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"{metric_name}.results[{index}] is missing {result_id_key}")
        if identifier in seen:
            raise ValueError(f"{metric_name} contains duplicate result ID {identifier}")
        if status not in {"scored", "error", "invalid_score", "no_retrieved_context"}:
            raise ValueError(f"{metric_name} contains unsupported status {status!r}")
        seen.add(identifier)
        observed_statuses[status] += 1
        normalized_row = {
            result_id_key: identifier,
            "status": status,
            "score": row.get("score"),
            "error_type": row.get("error_type"),
        }
        if status == "scored":
            score = normalized_row["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"{metric_name} scored row {identifier} has no numeric score")
            if not 0.0 <= float(score) <= 1.0:
                raise ValueError(f"{metric_name} scored row {identifier} is outside [0, 1]")
            normalized_row["score"] = float(score)
        normalized_results.append(normalized_row)

    if results:
        expected_counts = {
            "scored": scored_count,
            "error": error_count,
            "invalid_score": invalid_score_count,
            "no_retrieved_context": no_context_count,
        }
        for status, expected in expected_counts.items():
            if observed_statuses[status] != expected:
                raise ValueError(
                    f"{metric_name} {status} count is {expected}, "
                    f"but result rows contain {observed_statuses[status]}"
                )

    mean_value = summary.get("mean")
    if mean_value is None:
        mean_value = summary.get("mean_faithfulness")
    if mean_value is not None:
        if isinstance(mean_value, bool) or not isinstance(mean_value, (int, float)):
            raise ValueError(f"{metric_name}.mean must be numeric or null")
        if not 0.0 <= float(mean_value) <= 1.0:
            raise ValueError(f"{metric_name}.mean is outside [0, 1]")
        mean_value = float(mean_value)
        computed_mean = (
            sum(row["score"] for row in normalized_results if row["status"] == "scored")
            / scored_count
            if scored_count
            else None
        )
        if computed_mean is not None and abs(computed_mean - mean_value) > 1e-9:
            raise ValueError(f"{metric_name}.mean does not match its scored per-case rows")
    elif scored_count:
        raise ValueError(f"{metric_name} has scored rows but no mean")

    status = summary.get("status")
    if not isinstance(status, str) or not status:
        status = (
            "scored" if scored_count and not error_count and not invalid_score_count
            else "partial" if scored_count
            else "all_samples_failed" if sample_count
            else "no_samples"
        )

    return {
        "metric": metric_name,
        "status": status,
        "mean": mean_value,
        "sample_count": sample_count,
        "scored_count": scored_count,
        "score_coverage": scored_count / sample_count if sample_count else None,
        "error_count": error_count,
        "invalid_score_count": invalid_score_count,
        "no_retrieved_context_count": no_context_count,
        "results": normalized_results,
        "note": summary.get("note"),
    }


def _not_provided(metric_name: str, reason: str) -> dict[str, Any]:
    return {
        "metric": metric_name,
        "status": "not_provided",
        "mean": None,
        "sample_count": 0,
        "scored_count": 0,
        "score_coverage": None,
        "error_count": 0,
        "invalid_score_count": 0,
        "no_retrieved_context_count": 0,
        "results": [],
        "note": reason,
    }


def build_unified_report(
    *,
    faithfulness_report: dict[str, Any] | None = None,
    context_report: dict[str, Any] | None = None,
    answer_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build metric-specific summaries while retaining independent denominators."""

    if not any((faithfulness_report, context_report, answer_report)):
        raise ValueError("Provide at least one completed metric report")

    metrics: dict[str, dict[str, Any]] = {
        name: _not_provided(name, "No corresponding metric report was supplied.")
        for name in METRIC_NAMES
    }
    source_reports: dict[str, dict[str, Any]] = {}

    if faithfulness_report is not None:
        results = faithfulness_report.get("results")
        if not isinstance(results, list):
            raise ValueError("Faithfulness report results must be a list")
        sample_count = _non_negative_int(
            faithfulness_report.get("input_sample_count"),
            field="faithfulness.input_sample_count",
        )
        summary = {
            "sample_count": sample_count,
            "scored_count": faithfulness_report.get("scored_count"),
            "error_count": faithfulness_report.get("error_count"),
            "invalid_score_count": faithfulness_report.get("invalid_score_count"),
            "mean_faithfulness": faithfulness_report.get("mean_faithfulness"),
            "results": results,
        }
        metrics["faithfulness"] = _score_summary(
            metric_name="faithfulness",
            summary=summary,
            result_id_key="sample_id",
        )
        source_reports["faithfulness"] = faithfulness_report

    if context_report is not None:
        for metric_name in ("context_precision", "context_recall"):
            summary = context_report.get(metric_name)
            if not isinstance(summary, dict):
                raise TypeError(f"Context report is missing {metric_name}")
            metrics[metric_name] = _score_summary(
                metric_name=metric_name,
                summary=summary,
                result_id_key="query_id",
            )
        source_reports["context"] = context_report

    if answer_report is not None:
        for metric_name in ("answer_relevancy", "answer_correctness"):
            summary = answer_report.get(metric_name)
            if not isinstance(summary, dict):
                raise TypeError(f"Answer report is missing {metric_name}")
            if summary.get("status") == "blocked_missing_approved_references":
                metrics[metric_name] = {
                    **_not_provided(
                        metric_name,
                        summary.get("note")
                        or "Awaiting independently reviewed reference answers.",
                    ),
                    "status": "blocked_missing_approved_references",
                    "sample_count": _non_negative_int(
                        summary.get("sample_count", 0),
                        field=f"{metric_name}.sample_count",
                    ),
                }
                continue
            metrics[metric_name] = _score_summary(
                metric_name=metric_name,
                summary=summary,
                result_id_key="sample_id",
            )
            if metric_name == "answer_correctness":
                metrics[metric_name]["reference_count"] = answer_report.get(
                    "answer_correctness", {}
                ).get("reference_count")
        source_reports["answer"] = answer_report

    provenance_entries: list[tuple[str, dict[str, Any]]] = []
    if faithfulness_report is not None:
        metadata = faithfulness_report.get("input_metadata") or {}
        provenance_entries.append(("faithfulness", metadata))
    if context_report is not None:
        provenance_entries.append(("context", context_report))
    if answer_report is not None:
        metadata = answer_report.get("input_metadata") or {}
        provenance_entries.append(("answer", metadata))

    hashes = {
        str(metadata["dataset_sha256"] if "dataset_sha256" in metadata else metadata["source_dataset_sha256"])
        for _, metadata in provenance_entries
        if metadata.get("dataset_sha256") or metadata.get("source_dataset_sha256")
    }
    versions = {
        str(
            metadata.get("dataset_version")
            or metadata.get("source_dataset_version")
        )
        for _, metadata in provenance_entries
        if metadata.get("dataset_version") or metadata.get("source_dataset_version")
    }
    if len(hashes) > 1:
        raise ValueError("Metric reports use different dataset SHA-256 snapshots")
    if len(versions) > 1:
        raise ValueError("Metric reports use different dataset versions")

    folds_by_report: dict[str, list[str]] = {}
    for name, metadata in provenance_entries:
        folds = metadata.get("fold_ids")
        if not isinstance(folds, list):
            fold_id = metadata.get("fold_id")
            folds = [fold_id] if isinstance(fold_id, str) else []
        folds_by_report[name] = sorted({item for item in folds if isinstance(item, str)})

    source_provenance = {
        "dataset_version": next(iter(versions)) if versions else None,
        "dataset_sha256": next(iter(hashes)) if hashes else None,
        "folds_by_report": folds_by_report,
        "run_timestamps_utc": {
            name: report.get("run_timestamp_utc")
            for name, report in source_reports.items()
        },
        "judge_models": {
            "faithfulness": faithfulness_report.get("judge_model")
            if faithfulness_report else None,
            "context": context_report.get("judge_model") if context_report else None,
            "answer": answer_report.get("judge_model") if answer_report else None,
        },
        "embedding_models": {
            "answer": answer_report.get("embedding_model") if answer_report else None,
        },
        "providers": {
            "faithfulness": faithfulness_report.get("provider") if faithfulness_report else None,
            "context": context_report.get("provider") if context_report else None,
            "answer": answer_report.get("provider") if answer_report else None,
        },
    }

    context_details = None
    if context_report is not None:
        expected = context_report.get("expected_test_query_count")
        retrieved = context_report.get("retrieval_record_count")
        references = context_report.get("approved_reference_count")
        context_details = {
            "split": context_report.get("split"),
            "expected_test_query_count": expected,
            "retrieval_record_count": retrieved,
            "retrieval_coverage": (
                retrieved / expected
                if isinstance(expected, int) and expected > 0 and isinstance(retrieved, int)
                else None
            ),
            "approved_reference_count": references,
            "matched_query_count": context_report.get("matched_query_count"),
            "retrieval_query_ids_without_reference_answers": context_report.get(
                "retrieval_query_ids_without_reference_answers", []
            ),
        }

    limitations = [
        "Metric means use metric-specific samples and must not be averaged across metric families.",
        "Unscored, failed, invalid, blocked, and absent metrics are not assigned zero.",
        "Ragas outputs are model-assisted diagnostics, not independent factual gold labels.",
        "Do not use these results to configure the production evidence gate without a separate, independently reviewed validation study.",
    ]
    if context_report is None:
        limitations.append(
            "Context Precision/Recall were not supplied; an AI-reviewed Golden Dataset has not yet been scored. AI-generated references must not be described as independent human gold truth."
        )

    return {
        "schema_version": "ragas-unified-evaluation-report-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "provenance": source_provenance,
        "context_test_coverage": context_details,
        "metrics": metrics,
        "limitations": limitations,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact executive report plus per-metric coverage details."""

    lines = [
        "# KnowledgePilot — Unified RAG Evaluation Report",
        "",
        f"Generated (UTC): {report['generated_at_utc']}",
        "",
        "## Evaluation summary",
        "",
        "| Metric | Status | Mean | Scored / attempted | Coverage | Errors | Invalid |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in METRIC_NAMES:
        metric = report["metrics"][name]
        mean = "—" if metric["mean"] is None else f"{metric['mean']:.4f}"
        sample_count = metric["sample_count"]
        coverage = (
            "—"
            if metric["score_coverage"] is None
            else f"{metric['score_coverage'] * 100:.1f}%"
        )
        lines.append(
            f"| {name.replace('_', ' ').title()} | {metric['status']} | {mean} | "
            f"{metric['scored_count']} / {sample_count} | {coverage} | "
            f"{metric['error_count']} | {metric['invalid_score_count']} |"
        )

    provenance = report["provenance"]
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Dataset version: `{provenance['dataset_version'] or 'not supplied'}`",
            f"- Dataset SHA-256: `{provenance['dataset_sha256'] or 'not supplied'}`",
            f"- Folds by report: `{json.dumps(provenance['folds_by_report'], sort_keys=True)}`",
            f"- Judge models: `{json.dumps(provenance['judge_models'], sort_keys=True)}`",
            f"- Embedding models: `{json.dumps(provenance['embedding_models'], sort_keys=True)}`",
            "",
        ]
    )
    context = report.get("context_test_coverage")
    if context is not None:
        coverage = context.get("retrieval_coverage")
        coverage_text = "not available" if coverage is None else f"{coverage * 100:.1f}%"
        lines.extend(
            [
                "## Context test-set coverage",
                "",
                f"- Split: `{context.get('split')}`",
                f"- Retrieval records: {context.get('retrieval_record_count')} / {context.get('expected_test_query_count')} ({coverage_text})",
                f"- Reviewed references: {context.get('reviewed_reference_count', context.get('approved_reference_count'))}",
                f"- Matched query IDs: {context.get('matched_query_count')}",
                "",
            ]
        )

    lines.extend(["## Per-case results", ""])
    for name in METRIC_NAMES:
        metric = report["metrics"][name]
        lines.extend([f"### {name.replace('_', ' ').title()}", ""])
        if not metric["results"]:
            lines.append(metric.get("note") or "No per-case scores were supplied.")
            lines.append("")
            continue
        lines.extend(
            [
                "| ID | Status | Score | Error |",
                "|---|---|---:|---|",
            ]
        )
        id_key = "query_id" if name.startswith("context_") else "sample_id"
        for row in metric["results"]:
            score = "—" if row["score"] is None else f"{row['score']:.4f}"
            lines.append(
                f"| {row[id_key]} | {row['status']} | {score} | {row['error_type'] or '—'} |"
            )
        lines.append("")

    lines.extend(["## Interpretation and limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    lines.append("")
    return "\n".join(lines)


def write_unified_report(
    *,
    faithfulness_path: Path | None,
    context_path: Path | None,
    answer_path: Path | None,
    output_json: Path,
    output_markdown: Path,
) -> dict[str, Any]:
    faithfulness = (
        load_report(
            faithfulness_path,
            expected_schema="ragas-faithfulness-report-v1",
        )
        if faithfulness_path else None
    )
    context = (
        load_report(
            context_path,
            expected_schema="ragas-context-metrics-report-v1",
        )
        if context_path else None
    )
    answer = (
        load_report(
            answer_path,
            expected_schema="ragas-answer-metrics-report-v1",
        )
        if answer_path else None
    )
    report = build_unified_report(
        faithfulness_report=faithfulness,
        context_report=context,
        answer_report=answer,
    )
    report["source_files"] = {
        "faithfulness": faithfulness_path.name if faithfulness_path else None,
        "context": context_path.name if context_path else None,
        "answer": answer_path.name if answer_path else None,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    output_markdown.write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faithfulness-report", type=Path, default=None)
    parser.add_argument("--context-report", type=Path, default=None)
    parser.add_argument("--answer-report", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    resolve = lambda path: path if path is None or path.is_absolute() else ROOT / path
    report = write_unified_report(
        faithfulness_path=resolve(args.faithfulness_report),
        context_path=resolve(args.context_report),
        answer_path=resolve(args.answer_report),
        output_json=resolve(args.output_json),
        output_markdown=resolve(args.output_md),
    )
    print(f"Dataset version: {report['provenance']['dataset_version']}")
    print(f"Dataset SHA-256: {report['provenance']['dataset_sha256']}")
    for name in METRIC_NAMES:
        metric = report["metrics"][name]
        print(
            f"{name}: status={metric['status']}, mean={metric['mean']}, "
            f"scored={metric['scored_count']}/{metric['sample_count']}"
        )
    print(f"JSON report: {resolve(args.output_json)}")
    print(f"Markdown report: {resolve(args.output_md)}")


if __name__ == "__main__":
    main()