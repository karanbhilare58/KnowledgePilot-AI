"""Run Ragas Answer Relevancy and reviewed-reference Answer Correctness."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy

from experiments.evaluation.ragas.answer_metrics import (
    ANSWER_METRICS_INPUT_SCHEMA_VERSION,
    AnswerMetricsSample,
    score_answer_correctness,
    score_answer_relevancy,
)
from experiments.evaluation.ragas.bge_embeddings import ProjectBgeEmbeddings
from experiments.evaluation.ragas.context_metrics import (
    load_approved_reference_answers,
    load_reviewed_golden_reference_answers,
)
from experiments.evaluation.ragas.groq_judge import create_groq_ragas_judge

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = Path("experiments/retrieval/evaluation_dataset_v4.json")
DEFAULT_OUTPUT = Path("experiments/evaluation/ragas/runs/answer_metrics_scores.json")


def load_answer_metrics_inputs(
    path: Path,
) -> tuple[dict[str, Any], list[AnswerMetricsSample]]:
    """Load a versioned answer JSONL export and reject malformed/duplicate rows."""

    if not path.is_file():
        raise FileNotFoundError(f"Answer metrics input file does not exist: {path}")
    with path.open(encoding="utf-8") as handle:
        try:
            header = json.loads(handle.readline())
        except json.JSONDecodeError as exc:
            raise ValueError("Answer metrics JSONL export has an invalid header") from exc
        if (
            not isinstance(header, dict)
            or header.get("record_type") != "metadata"
            or header.get("schema_version") != ANSWER_METRICS_INPUT_SCHEMA_VERSION
            or not isinstance(header.get("metadata"), dict)
        ):
            raise ValueError("Unsupported answer metrics JSONL metadata header")

        samples: list[AnswerMetricsSample] = []
        seen_ids: set[str] = set()
        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or record.pop("record_type", None) != "sample":
                    raise ValueError("Expected an answer metrics sample")
                sample = AnswerMetricsSample.model_validate(record)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                raise ValueError(
                    f"Invalid answer metrics sample at line {line_number}: {type(exc).__name__}"
                ) from exc
            if sample.sample_id in seen_ids:
                raise ValueError(f"Duplicate answer metrics sample ID: {sample.sample_id}")
            seen_ids.add(sample.sample_id)
            samples.append(sample)
    if not samples:
        raise ValueError("Answer metrics input contains no completed answers")
    return header["metadata"], samples


def _summarize(rows: list[Any]) -> dict[str, Any]:
    counts = Counter(item.status for item in rows)
    valid = [item.score for item in rows if item.status == "scored" and item.score is not None]
    return {
        "status": (
            "scored"
            if valid
            else "all_samples_failed"
            if rows
            else "no_samples"
        ),
        "sample_count": len(rows),
        "scored_count": len(valid),
        "error_count": counts["error"],
        "invalid_score_count": counts["invalid_score"],
        "mean": sum(valid) / len(valid) if valid else None,
        "results": [item.model_dump(mode="json") for item in rows],
    }


async def evaluate_answer_metrics(
    *,
    input_path: Path,
    dataset_path: Path,
    output_path: Path,
    reference_answers_path: Path | None = None,
    golden_dataset_path: Path | None = None,
    judge_model: str | None = None,
    timeout_seconds: float = 45.0,
    relevance_strictness: int = 3,
) -> dict[str, Any]:
    """Evaluate completed answers; correctness stays blocked without reviewed refs."""

    input_metadata, samples = load_answer_metrics_inputs(input_path)
    if reference_answers_path is not None and golden_dataset_path is not None:
        raise ValueError(
            "Provide only one of reference_answers_path or golden_dataset_path"
        )
    references: dict[str, str] | None = None
    reference_metadata: dict[str, Any] | None = None
    if golden_dataset_path is not None:
        reference_metadata, approved = load_reviewed_golden_reference_answers(
            golden_path=golden_dataset_path,
            dataset_path=dataset_path,
            expected_split="test",
        )
        if input_metadata.get("dataset_sha256") != reference_metadata.get(
            "source_dataset_sha256"
        ):
            raise ValueError("Answer samples and Golden Dataset use different dataset snapshots")
        if input_metadata.get("dataset_version") != reference_metadata.get(
            "source_dataset_version"
        ):
            raise ValueError("Answer samples and Golden Dataset use different dataset versions")
        references = {
            query_id: record.reference_answer or ""
            for query_id, record in approved.items()
        }
    elif reference_answers_path is not None:
        reference_metadata, approved = load_approved_reference_answers(
            reference_path=reference_answers_path,
            dataset_path=dataset_path,
            expected_split="test",
        )
        if input_metadata.get("dataset_sha256") != reference_metadata.get(
            "source_dataset_sha256"
        ):
            raise ValueError("Answer samples and reference answers use different dataset snapshots")
        if input_metadata.get("dataset_version") != reference_metadata.get(
            "source_dataset_version"
        ):
            raise ValueError("Answer samples and reference answers use different dataset versions")
        references = {
            query_id: record.reference_answer or ""
            for query_id, record in approved.items()
        }

    embeddings = ProjectBgeEmbeddings(project_root=ROOT)
    try:
        async with create_groq_ragas_judge(
            model=judge_model,
            timeout_seconds=timeout_seconds,
            max_retries=0,
        ) as judge:
            relevancy_metric = AnswerRelevancy(
                llm=judge.llm,
                embeddings=embeddings,
                strictness=relevance_strictness,
            )
            relevancy_rows = await score_answer_relevancy(samples, relevancy_metric)

            correctness_rows = []
            if references is not None:
                correctness_metric = AnswerCorrectness(
                    llm=judge.llm,
                    embeddings=embeddings,
                    weights=[0.75, 0.25],
                    beta=1.0,
                )
                correctness_rows = await score_answer_correctness(
                    samples,
                    references,
                    correctness_metric,
                )
    finally:
        embeddings.close()

    correctness_summary = _summarize(correctness_rows)
    if references is None:
        correctness_summary = {
            "status": "blocked_missing_approved_references",
            "sample_count": 0,
            "scored_count": 0,
            "error_count": 0,
            "invalid_score_count": 0,
            "mean": None,
            "results": [],
            "note": (
                "Provide the complete independently reviewed test reference-answer "
                "file to run Answer Correctness. No model-generated references are accepted."
            ),
        }
    elif not correctness_rows:
        correctness_summary["status"] = "no_answered_reference_matches"

    report = {
        "schema_version": "ragas-answer-metrics-report-v1",
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "provider": "groq",
        "judge_model": judge.model,
        "embedding_model": embeddings.model,
        "embedding_dimension": embeddings.dimension,
        "input_metadata": input_metadata,
        "input_sample_count": len(samples),
        "answer_relevancy": _summarize(relevancy_rows),
        "answer_correctness": {
            **correctness_summary,
            **(
                {
                    "reference_metadata": reference_metadata,
                    "reference_source": reference_metadata.get(
                        "reference_source", "legacy-ragas-reference-file"
                    ),
                    "reference_review_status": reference_metadata.get("review_status", "approved"),
                    "reference_review_method": reference_metadata.get("review_method", "human"),
                    "reference_review_model": reference_metadata.get("review_model"),
                    "reference_review_prompt_version": reference_metadata.get("review_prompt_version"),
                    "reference_review_prompt_sha256": reference_metadata.get("review_prompt_sha256"),
                    "reference_source_template_sha256": reference_metadata.get("source_template_sha256"),
                    "reference_review_blinding": reference_metadata.get("review_blinding"),
                    "reference_review_execution_note": reference_metadata.get("review_execution_note"),
                    "ai_review_warning": reference_metadata.get("ai_review_warning"),
                    "reference_count": len(references or {}),
                    "answered_reference_match_count": len(correctness_rows),
                }
                if references is not None
                else {}
            ),
        },
        "limitations": (
            "Answer Relevancy is an LLM-generated-question cosine-similarity diagnostic "
            "using the same BGE query encoder as the project retriever. Answer Correctness "
            "combines LLM factuality classification and BGE semantic similarity against "
            "source-grounded reviewed references. AI-reviewed references are not "
            "independent human gold truth. Both remain model-assisted diagnostics and must "
            "not configure production evidence gates. Abstentions and pipeline errors are "
            "excluded from answer metrics and must be monitored separately."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reference-answers", type=Path, default=None)
    parser.add_argument("--golden-dataset", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    parser.add_argument("--relevance-strictness", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args(argv)
    resolve = lambda path: path if path is None or path.is_absolute() else ROOT / path
    report = asyncio.run(
        evaluate_answer_metrics(
            input_path=resolve(args.inputs),
            dataset_path=resolve(args.dataset),
            reference_answers_path=resolve(args.reference_answers),
            golden_dataset_path=resolve(args.golden_dataset),
            output_path=resolve(args.output),
            judge_model=args.model,
            timeout_seconds=args.timeout_seconds,
            relevance_strictness=args.relevance_strictness,
        )
    )
    print(f"Judge model: {report['judge_model']}")
    print(f"Embedding model: {report['embedding_model']} ({report['embedding_dimension']} dimensions)")
    print(f"Answer Relevancy: {report['answer_relevancy']['mean']}")
    print(f"Answer Correctness status: {report['answer_correctness']['status']}")
    print(f"Answer Correctness: {report['answer_correctness']['mean']}")
    print(f"Report: {resolve(args.output)}")


if __name__ == "__main__":
    main()