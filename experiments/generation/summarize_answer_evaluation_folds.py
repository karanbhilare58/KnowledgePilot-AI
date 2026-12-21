"""Validate and aggregate the two grouped source-holdout answer evaluations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

from experiments.generation.run_answer_evaluation import (
    DEFAULT_DATASET,
    answerability_metrics,
    semantic_verification_metrics,
    summarize_latency,
)
from experiments.retrieval.run_retrieval_evaluation import ROOT, load_evaluation_dataset

DEFAULT_FOLD_A = ROOT / "experiments/generation/answer_evaluation_v4_fold_a_results.json"
DEFAULT_FOLD_B = ROOT / "experiments/generation/answer_evaluation_v4_fold_b_results.json"
DEFAULT_JSON = ROOT / "experiments/generation/answer_evaluation_v4_out_of_fold_results.json"
DEFAULT_MARKDOWN = ROOT / "experiments/generation/answer_evaluation_v4_out_of_fold_results.md"
COMPARABLE_CONFIG_FIELDS = (
    "answer_model",
    "verifier_model",
    "embedding_model",
    "device",
    "chunk_size",
    "chunk_overlap",
    "top_k",
    "candidate_k",
    "max_passages",
    "max_context_characters",
    "max_completion_tokens",
    "verifier_max_completion_tokens",
    "provider",
)


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON report {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"JSON report must contain an object: {path}")
    return value


def validate_full_fold_reports(
    reports: list[dict[str, Any]],
    *,
    dataset: dict[str, Any],
) -> None:
    """Require exactly the two complete, non-overlapping, expected test folds."""

    if {report.get("fold_id") for report in reports} != {"fold_a", "fold_b"}:
        raise ValueError("Exactly one report for fold_a and fold_b is required")
    if len(reports) != 2:
        raise ValueError("Exactly two fold reports are required")

    folds = {
        fold["fold_id"]: fold for fold in dataset["external_corpus"]["folds"]
    }
    seen_ids: set[str] = set()
    baseline_config: dict[str, Any] | None = None
    for report in sorted(reports, key=lambda item: item["fold_id"]):
        fold_id = report["fold_id"]
        if report.get("dataset_version") != dataset["version"]:
            raise ValueError(f"{fold_id} report uses a different dataset version")
        if report.get("evaluation_mode") != "full_held_out":
            raise ValueError(f"{fold_id} report is not a full held-out evaluation")

        fold = folds[fold_id]
        test_sources = set(fold["test_source_documents"])
        expected_ids = {
            item["id"]: item
            for item in dataset["queries"]
            if item.get("scope_source") in test_sources
        }
        rows = report.get("queries")
        actual_ids = {row.get("id") for row in rows} if isinstance(rows, list) else set()
        if report.get("query_count") != len(expected_ids) or actual_ids != set(expected_ids):
            raise ValueError(
                f"{fold_id} must contain every expected held-out query exactly once "
                f"({len(expected_ids)} expected, {len(actual_ids)} found)"
            )
        if len(rows) != len(actual_ids):
            raise ValueError(f"{fold_id} report contains duplicate query rows")
        for row in rows:
            expected_query = expected_ids[row["id"]]
            if row.get("answerable") is not expected_query["answerable"]:
                raise ValueError(
                    f"{fold_id} query {row['id']} answerability label differs from dataset v4"
                )
            if row.get("scope_source") != expected_query.get("scope_source"):
                raise ValueError(
                    f"{fold_id} query {row['id']} source scope differs from dataset v4"
                )
        if seen_ids.intersection(actual_ids):
            raise ValueError("The two held-out folds overlap in query IDs")
        seen_ids.update(actual_ids)

        config = {field: report.get(field) for field in COMPARABLE_CONFIG_FIELDS}
        if baseline_config is None:
            baseline_config = config
        elif config != baseline_config:
            raise ValueError(
                "Fold reports use different model or evaluation configurations; "
                "out-of-fold aggregation would not be comparable"
            )


def _citation_metrics(reports: list[dict[str, Any]]) -> dict[str, Any]:
    cited = sum(report["citations"]["cited_chunk_count"] for report in reports)
    relevant = sum(
        report["citations"]["relevant_cited_chunk_count"] for report in reports
    )
    unanswerable_citations = sum(
        report["citations"]["unanswerable_citation_count"] for report in reports
    )
    unanswerable_queries_with_citations = sum(
        report["citations"]["unanswerable_queries_with_citations"]
        for report in reports
    )
    unanswerable_count = sum(report["unanswerable_query_count"] for report in reports)
    answerable_citations = cited - unanswerable_citations
    gold_spans = sum(
        report["citations"]["gold_evidence_span_count"] for report in reports
    )
    covered_spans = sum(
        report["citations"]["gold_evidence_spans_covered"] for report in reports
    )
    return {
        "all_query_citation_precision": relevant / cited if cited else None,
        "answerable_query_citation_precision": (
            relevant / answerable_citations if answerable_citations else None
        ),
        "answerable_query_citation_recall": (
            covered_spans / gold_spans if gold_spans else 0.0
        ),
        "cited_chunk_count": cited,
        "relevant_cited_chunk_count": relevant,
        "answerable_cited_chunk_count": answerable_citations,
        "gold_evidence_span_count": gold_spans,
        "gold_evidence_spans_covered": covered_spans,
        "unanswerable_citation_count": unanswerable_citations,
        "unanswerable_queries_with_citations": unanswerable_queries_with_citations,
        "unanswerable_query_citation_rate": (
            unanswerable_queries_with_citations / unanswerable_count
            if unanswerable_count
            else 0.0
        ),
    }


def _gate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        row
        for row in rows
        if row.get("retrieval_succeeded")
        and row.get("gate_status") in {"sufficient", "insufficient"}
    ]
    tp = sum(row["answerable"] and row["gate_status"] == "sufficient" for row in eligible)
    fn = sum(row["answerable"] and row["gate_status"] == "insufficient" for row in eligible)
    fp = sum((not row["answerable"]) and row["gate_status"] == "sufficient" for row in eligible)
    tn = sum((not row["answerable"]) and row["gate_status"] == "insufficient" for row in eligible)
    answerable_acceptance = tp / (tp + fn) if tp + fn else 0.0
    unanswerable_rejection = tn / (tn + fp) if tn + fp else 0.0
    answerable_count = tp + fn
    unanswerable_count = tn + fp
    return {
        "query_count": len(eligible),
        "retrieval_failures_excluded": sum(not row.get("retrieval_succeeded") for row in rows),
        "no_candidate_count": sum(
            not row.get("top_results")
            for row in eligible
        ),
        "undetermined_gate_decisions": sum(
            row.get("retrieval_succeeded")
            and row.get("gate_status") not in {"sufficient", "insufficient"}
            for row in rows
        ),
        "confusion_matrix": {
            "answerable_accepted": tp,
            "answerable_rejected": fn,
            "unanswerable_accepted": fp,
            "unanswerable_rejected": tn,
        },
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "answerable_acceptance": answerable_acceptance,
        "unanswerable_rejection": unanswerable_rejection,
        "balanced_accuracy": (answerable_acceptance + unanswerable_rejection) / 2.0,
        "false_acceptance_count": fp,
        "false_abstention_count": fn,
        "false_acceptance_rate": fp / unanswerable_count if unanswerable_count else None,
        "false_abstention_rate": fn / answerable_count if answerable_count else None,
        "false_acceptance_rate_wilson_95": wilson_interval(fp, unanswerable_count),
        "false_abstention_rate_wilson_95": wilson_interval(fn, answerable_count),
        "answerable_acceptance_wilson_95": wilson_interval(tp, answerable_count),
        "unanswerable_rejection_wilson_95": wilson_interval(tn, unanswerable_count),
    }


def wilson_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> dict[str, float] | None:
    """Return a two-sided Wilson score interval for a binomial proportion.

    The interval describes finite-sample uncertainty only. It does not correct
    for label errors, clustered queries, or a mismatch between evaluation and
    deployment distributions. A missing denominator returns ``None``.
    """

    if isinstance(successes, bool) or not isinstance(successes, int):
        raise TypeError("successes must be an integer")
    if isinstance(trials, bool) or not isinstance(trials, int):
        raise TypeError("trials must be an integer")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("Require 0 <= successes <= trials")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if trials == 0:
        return None

    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    proportion = successes / trials
    z_squared = z * z
    denominator = 1.0 + z_squared / trials
    centre = (proportion + z_squared / (2.0 * trials)) / denominator
    margin = (
        z
        * (proportion * (1.0 - proportion) / trials + z_squared / (4.0 * trials**2))
        ** 0.5
        / denominator
    )
    return {
        "lower": max(0.0, centre - margin),
        "upper": min(1.0, centre + margin),
    }


def build_out_of_fold_summary(reports: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [
        row
        for report in sorted(reports, key=lambda item: item["fold_id"])
        for row in report["queries"]
    ]
    answerability = answerability_metrics(rows)
    citations = _citation_metrics(reports)
    semantic = semantic_verification_metrics(rows)
    latency = {
        "retrieval": summarize_latency(
            [row["latency_ms"]["retrieval"] for row in rows]
        ),
        "generation_provider": summarize_latency(
            [
                row["latency_ms"]["generation_provider"]
                for row in rows
                if row["provider_calls"]["generation"]
            ]
        ),
        "semantic_verification": summarize_latency(
            [
                row["latency_ms"]["semantic_verification"]
                for row in rows
                if row["provider_calls"]["verification"]
            ]
        ),
        "end_to_end": summarize_latency(
            [row["latency_ms"]["end_to_end"] for row in rows]
        ),
    }
    error_stages = Counter(
        row["error_stage"] for row in rows if row.get("error_stage") is not None
    )
    error_types = Counter(
        row["error_type"] for row in rows if row.get("error_type") is not None
    )
    quota_limited_queries = sum(
        "tokens per day" in str(row.get("error_message", "")).casefold()
        or "(tpd)" in str(row.get("error_message", "")).casefold()
        for row in rows
    )
    gate_reasons = Counter(
        row.get("gate_reason")
        or ("pipeline_error" if row["outcome"] == "error" else "unavailable")
        for row in rows
    )
    first = reports[0]
    return {
        "dataset_version": first["dataset_version"],
        "evaluation_mode": "two_fold_grouped_source_holdout",
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "fold_count": len(reports),
        "query_count": len(rows),
        "answerable_query_count": sum(bool(row["answerable"]) for row in rows),
        "unanswerable_query_count": sum(not bool(row["answerable"]) for row in rows),
        "configuration": {
            field: first.get(field) for field in COMPARABLE_CONFIG_FIELDS
        },
        "folds": [
            {
                "fold_id": report["fold_id"],
                "query_count": report["query_count"],
                "calibration_documents": report["calibration_documents"],
                "test_documents": report["test_documents"],
                "calibration_query_count": report["evidence_gate"]["calibration_query_count"],
                "calibration_threshold": report["evidence_gate"]["threshold"],
                "calibration_diagnostic": report["evidence_gate"]["calibration_diagnostic"],
                "held_out_gate": {
                    **_gate_metrics(report["queries"]),
                    "score_type": report["evidence_gate"].get("score_type"),
                    "threshold_from_calibration": report["evidence_gate"]["threshold"],
                },
            }
            for report in sorted(reports, key=lambda item: item["fold_id"])
        ],
        "answerability": answerability,
        "citations": citations,
        "semantic_verification": semantic,
        "gate_out_of_fold": _gate_metrics(rows),
        "latency": latency,
        "provider_calls": {
            "generation": sum(row["provider_calls"]["generation"] for row in rows),
            "verification": sum(row["provider_calls"]["verification"] for row in rows),
        },
        "retrieval_success_count": sum(bool(row["retrieval_succeeded"]) for row in rows),
        "retrieval_error_count": sum(not bool(row["retrieval_succeeded"]) for row in rows),
        "error_stage_counts": dict(error_stages),
        "error_type_counts": dict(error_types),
        "provider_quota_limited_query_count": quota_limited_queries,
        "gate_reason_counts": dict(gate_reasons),
        "limitations": first["limitations"],
        "queries": rows,
    }


def build_markdown_report(report: dict[str, Any]) -> str:
    answerability = report["answerability"]
    citations = report["citations"]
    gate = report["gate_out_of_fold"]

    def format_metric(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    def format_interval(value: dict[str, float] | None) -> str:
        if value is None:
            return "n/a"
        return f"{value['lower']:.3f}–{value['upper']:.3f}"

    lines = [
        "# End-to-end answer evaluation — dataset v4 out-of-fold summary",
        "",
        f"- Timestamp (UTC): {report['run_timestamp_utc']}",
        f"- Queries: {report['query_count']} ({report['answerable_query_count']} answerable, {report['unanswerable_query_count']} unanswerable)",
        f"- Folds: {report['fold_count']} grouped source-holdout folds",
        f"- Answer model: `{report['configuration']['answer_model']}`",
        f"- Verifier model: `{report['configuration']['verifier_model']}`",
        "",
        "## Answerability and abstention",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Answered / abstained / errors | {answerability['answered_count']} / {answerability['abstained_count']} / {answerability['error_count']} |",
        f"| Completed answer/abstain decisions | {answerability['successful_decision_count']} / {report['query_count']} |",
        f"| Decision completion rate | {answerability['success_rate']:.3f} |",
        f"| Successful-decision accuracy | {answerability['accuracy_on_successful_decisions']:.3f} |",
        f"| Balanced accuracy on successful decisions | {answerability['balanced_accuracy_on_successful_decisions']:.3f} |",
        f"| False acceptance rate | {answerability['false_acceptance_rate']:.3f} |",
        f"| False abstention rate, including errors | {answerability['false_abstention_rate_including_errors']:.3f} |",
        "",
        "## Citation alignment against annotated v4 evidence spans",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| All-query citation precision | {format_metric(citations['all_query_citation_precision'])} |",
        f"| Answerable-query citation precision | {format_metric(citations['answerable_query_citation_precision'])} |",
        f"| Answerable-query citation recall | {citations['answerable_query_citation_recall']:.3f} |",
        f"| Relevant cited chunks / all cited chunks | {citations['relevant_cited_chunk_count']} / {citations['cited_chunk_count']} |",
        f"| Gold spans covered / total | {citations['gold_evidence_spans_covered']} / {citations['gold_evidence_span_count']} |",
        f"| Unanswerable queries with citations | {citations['unanswerable_queries_with_citations']} / {report['unanswerable_query_count']} |",
        "",
        "## Out-of-fold evidence-gate decisions",
        "",
        f"- Gate decisions scored: {gate['query_count']}",
        f"- Retrieval failures excluded: {gate['retrieval_failures_excluded']}",
        f"- Answerable acceptance: {gate['answerable_acceptance']:.3f}",
        f"- Unanswerable rejection: {gate['unanswerable_rejection']:.3f}",
        f"- Balanced accuracy: {gate['balanced_accuracy']:.3f}",
        (
            f"- False acceptance: {format_metric(gate['false_acceptance_rate'])} "
            f"(95% Wilson CI {format_interval(gate['false_acceptance_rate_wilson_95'])})"
        ),
        (
            f"- False abstention: {format_metric(gate['false_abstention_rate'])} "
            f"(95% Wilson CI {format_interval(gate['false_abstention_rate_wilson_95'])})"
        ),
        "",
        "Each fold uses its own threshold selected from that fold's calibration sources. The out-of-fold result combines the decisions actually made under those two thresholds; it does not pool or recalibrate score values.",
        "",
        "## Fold-specific calibration and held-out diagnostics",
        "",
        "| Fold | Test queries | Calibration threshold | Balanced accuracy | False acceptance (95% CI) | False abstention (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for fold in report["folds"]:
        held_out_gate = fold["held_out_gate"]
        lines.append(
            f"| {fold['fold_id']} | {fold['query_count']} | {fold['calibration_threshold']:.6f} "
            f"| {held_out_gate['balanced_accuracy']:.3f} "
            f"| {format_metric(held_out_gate['false_acceptance_rate'])} "
            f"({format_interval(held_out_gate['false_acceptance_rate_wilson_95'])}) "
            f"| {format_metric(held_out_gate['false_abstention_rate'])} "
            f"({format_interval(held_out_gate['false_abstention_rate_wilson_95'])}) |"
        )
    lines.extend(
        [
            "",
            "The 95% Wilson intervals describe binomial sampling uncertainty only. They do not account for provisional AI-authored labels, dependence among questions from the same source document, or deployment distribution shift. The small per-fold sample sizes therefore remain a major limitation.",
            "",
            "## Semantic verifier diagnostics",
            "",
            f"- Claims checked: {report['semantic_verification']['claim_count']}",
            f"- Supported / contradicted / insufficient: {report['semantic_verification']['supported']} / {report['semantic_verification']['contradicted']} / {report['semantic_verification']['insufficient']}",
            "- These are LLM verifier judgments, not independent human labels.",
            "",
            "## Latency",
            "",
            "| Stage | Mean ms | Median ms | p95 ms | Samples |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for stage, metrics in report["latency"].items():
        lines.append(
            f"| {stage} | {metrics['mean_ms']:.1f} | {metrics['median_ms']:.1f} | {metrics['p95_ms']:.1f} | {metrics['samples']} |"
        )
    if report["provider_quota_limited_query_count"]:
        lines.extend(
            [
                "",
                "**Quota warning:** provider daily-token-quota failures affected this run. Answerability and latency summaries are operational diagnostics, not an uncontaminated comparison of model quality across source folds.",
            ]
        )
    lines.extend(
        [
            "",
            f"- Provider calls — generation: {report['provider_calls']['generation']}; verification: {report['provider_calls']['verification']}",
            f"- Retrieval errors: {report['retrieval_error_count']}",
            f"- Queries blocked by provider daily token quotas: {report['provider_quota_limited_query_count']}",
            f"- Pipeline errors by stage: `{json.dumps(report['error_stage_counts'], sort_keys=True)}`",
            f"- Pipeline error types: `{json.dumps(report['error_type_counts'], sort_keys=True)}`",
            "",
            "## Limitations",
            "",
            "Answerability metrics evaluate answer-versus-abstain decisions, not exact answer correctness or completeness; the dataset has no canonical natural-language answer keys. Citation metrics measure overlap with provisional annotated source spans, not full factual correctness. Semantic verifier outcomes are model judgments. The v4 labels are project-authored and AI-audited, not independent human annotations. The fold thresholds are evaluation diagnostics, not production configuration.",
            "",
            "See the JSON report for the two fold details and all 64 per-query records.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--fold-a-json", type=Path, default=DEFAULT_FOLD_A)
    parser.add_argument("--fold-b-json", type=Path, default=DEFAULT_FOLD_B)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else ROOT / path

    dataset_path = resolve(args.dataset)
    reports = [load_json(resolve(args.fold_a_json)), load_json(resolve(args.fold_b_json))]
    dataset = load_evaluation_dataset(dataset_path)
    validate_full_fold_reports(reports, dataset=dataset)
    summary = build_out_of_fold_summary(reports)
    output_json = resolve(args.output_json)
    output_md = resolve(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown = build_markdown_report(summary)
    output_md.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"JSON report: {output_json}")
    print(f"Markdown report: {output_md}")


if __name__ == "__main__":
    main()