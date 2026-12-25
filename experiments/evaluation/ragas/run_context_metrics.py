"""Run Ragas Context Precision and Context Recall on reviewed test references."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragas.metrics.collections import ContextPrecision, ContextRecall

from experiments.evaluation.ragas.context_metrics import (
    load_approved_reference_answers,
    load_reviewed_golden_reference_answers,
    merge_context_retrieval_inputs,
    score_context_metric,
    validate_test_reference_context_coverage,
)
from experiments.evaluation.ragas.groq_judge import create_groq_ragas_judge

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = Path("experiments/retrieval/evaluation_dataset_v4.json")
DEFAULT_OUTPUT = Path("experiments/evaluation/ragas/runs/context_metrics_scores.json")


def summarize_scores(rows: list[Any]) -> dict[str, Any]:
    counts = Counter(item.status for item in rows)
    valid = [item.score for item in rows if item.status == "scored" and item.score is not None]
    return {
        "sample_count": len(rows),
        "scored_count": len(valid),
        "error_count": counts["error"],
        "invalid_score_count": counts["invalid_score"],
        "no_retrieved_context_count": counts["no_retrieved_context"],
        "mean": sum(valid) / len(valid) if valid else None,
        "results": [item.model_dump(mode="json") for item in rows],
    }


async def evaluate_context_metrics(
    *,
    dataset_path: Path,
    references_path: Path | None,
    contexts_paths: Sequence[Path],
    output_path: Path,
    golden_dataset_path: Path | None = None,
    model: str | None = None,
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    """Score reviewed references and matching test retrievals with explicit provenance."""

    if (references_path is None) == (golden_dataset_path is None):
        raise ValueError(
            "Provide exactly one of references_path or golden_dataset_path"
        )
    if golden_dataset_path is not None:
        reference_metadata, references = load_reviewed_golden_reference_answers(
            golden_path=golden_dataset_path,
            dataset_path=dataset_path,
            expected_split="test",
        )
    else:
        assert references_path is not None
        reference_metadata, references = load_approved_reference_answers(
            reference_path=references_path,
            dataset_path=dataset_path,
            expected_split="test",
        )
    context_metadata, contexts = merge_context_retrieval_inputs(contexts_paths)
    if context_metadata.get("dataset_sha256") != reference_metadata.get(
        "source_dataset_sha256"
    ):
        raise ValueError("Reference answers and retrieved contexts use different dataset snapshots")
    if context_metadata.get("dataset_version") != reference_metadata.get(
        "source_dataset_version"
    ):
        raise ValueError("Reference answers and retrieved contexts use different dataset versions")
    if context_metadata.get("split") != "test":
        raise ValueError("Context metrics require an untouched test-split retrieval export")
    if not contexts:
        raise ValueError("Context retrieval export contains no successful retrieval records")

    expected_test_query_ids = context_metadata.get("expected_test_query_ids")
    if not isinstance(expected_test_query_ids, list) or not expected_test_query_ids:
        raise ValueError(
            "Context retrieval export is missing the complete test query manifest; "
            "generate it with the retrieval-only holdout benchmark"
        )
    validate_test_reference_context_coverage(
        references=references,
        contexts=contexts,
        expected_test_query_ids=expected_test_query_ids,
    )

    matched_ids = set(references) & set(contexts)
    if not matched_ids:
        raise ValueError("No approved reference answers match the retrieved-context export")

    async with create_groq_ragas_judge(
        model=model,
        timeout_seconds=timeout_seconds,
        max_retries=0,
    ) as judge:
        precision_metric = ContextPrecision(llm=judge.llm)
        recall_metric = ContextRecall(llm=judge.llm)
        precision = await score_context_metric(
            references=references,
            contexts=contexts,
            metric=precision_metric,
        )
        recall = await score_context_metric(
            references=references,
            contexts=contexts,
            metric=recall_metric,
        )

    output = {
        "schema_version": "ragas-context-metrics-report-v1",
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "provider": "groq",
        "judge_model": judge.model,
        "dataset_version": reference_metadata["source_dataset_version"],
        "dataset_sha256": reference_metadata["source_dataset_sha256"],
        "split": "test",
        "fold_ids": context_metadata.get("fold_ids", []),
        "approved_reference_count": len(references),
        "reviewed_reference_count": len(references),
        "reference_review_status": reference_metadata.get("review_status", "approved"),
        "reference_review_method": reference_metadata.get("review_method", "human"),
        "reference_review_model": reference_metadata.get("review_model"),
        "reference_review_prompt_version": reference_metadata.get("review_prompt_version"),
        "reference_review_prompt_sha256": reference_metadata.get("review_prompt_sha256"),
        "reference_source_template_sha256": reference_metadata.get("source_template_sha256"),
        "reference_review_blinding": reference_metadata.get("review_blinding"),
        "reference_review_execution_note": reference_metadata.get("review_execution_note"),
        "ai_review_warning": reference_metadata.get("ai_review_warning"),
        "reference_source": reference_metadata.get(
            "reference_source", "legacy-ragas-reference-file"
        ),
        "golden_dataset_sha256": reference_metadata.get("golden_dataset_sha256"),
        "retrieval_record_count": len(contexts),
        "matched_query_count": len(matched_ids),
        "expected_test_query_count": len(expected_test_query_ids),
        "unmatched_reference_query_ids": sorted(set(references) - set(contexts)),
        "retrieval_query_ids_without_reference_answers": sorted(
            set(contexts) - set(references)
        ),
        "context_precision": summarize_scores(precision),
        "context_recall": summarize_scores(recall),
        "limitations": (
            "Scores use source-grounded reviewed reference answers and the exact top-k "
            "passages from the recorded retrieval run. Reference provenance states "
            "whether labels are AI-reviewed or legacy human-approved. AI-reviewed "
            "labels are not independent human gold truth. Only complete test references "
            "are scored. Retrieval-only rows are unanswerable test questions and are "
            "reported separately, not treated as missing references. Missing retrieval "
            "rows are reported as coverage gaps; empty "
            "contexts are not assigned artificial zero scores. Ragas judgments are "
            "model-assisted diagnostics, not independent factual gold labels, and "
            "must not configure the production evidence gate."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    reference_group = parser.add_mutually_exclusive_group(required=True)
    reference_group.add_argument("--reference-answers", type=Path)
    reference_group.add_argument("--golden-dataset", type=Path)
    parser.add_argument(
        "--retrieved-contexts",
        type=Path,
        action="append",
        required=True,
        help="Context JSONL export; repeat only for compatible disjoint exports",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    args = parser.parse_args(argv)
    resolve = lambda path: path if path is None or path.is_absolute() else ROOT / path
    dataset_path = resolve(args.dataset)
    references_path = resolve(args.reference_answers)
    golden_dataset_path = resolve(args.golden_dataset)
    context_paths = [resolve(path) for path in args.retrieved_contexts]
    output_path = resolve(args.output)
    report = asyncio.run(
        evaluate_context_metrics(
            dataset_path=dataset_path,
            references_path=references_path,
            golden_dataset_path=golden_dataset_path,
            contexts_paths=context_paths,
            output_path=output_path,
            model=args.model,
            timeout_seconds=args.timeout_seconds,
        )
    )
    print(f"Judge model: {report['judge_model']}")
    print(f"Reviewed references: {report['reviewed_reference_count']}")
    print(f"Matched retrieval records: {report['matched_query_count']}")
    print(f"Context Precision: {report['context_precision']['mean']}")
    print(f"Context Recall: {report['context_recall']['mean']}")
    print(f"Fold exports: {', '.join(report['fold_ids'])}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()