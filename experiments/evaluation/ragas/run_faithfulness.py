"""Score captured KnowledgePilot answers with the Ragas Faithfulness metric."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from ragas.metrics.collections import Faithfulness

from experiments.evaluation.ragas.faithfulness import (
    FAITHFULNESS_INPUT_SCHEMA_VERSION,
    FaithfulnessSample,
    score_faithfulness_samples,
)
from experiments.evaluation.ragas.groq_judge import create_groq_ragas_judge

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = Path("experiments/evaluation/ragas/runs/faithfulness_scores.json")


def load_faithfulness_inputs(path: Path) -> tuple[dict[str, Any], list[FaithfulnessSample]]:
    """Load a versioned JSONL export and reject duplicate/malformed samples."""

    if not path.is_file():
        raise FileNotFoundError(f"Faithfulness input file does not exist: {path}")
    with path.open(encoding="utf-8") as handle:
        first_line = handle.readline()
        try:
            header = json.loads(first_line)
        except json.JSONDecodeError as exc:
            raise ValueError("Faithfulness JSONL export has an invalid header") from exc
        if (
            not isinstance(header, dict)
            or header.get("record_type") != "metadata"
            or header.get("schema_version") != FAITHFULNESS_INPUT_SCHEMA_VERSION
            or not isinstance(header.get("metadata"), dict)
        ):
            raise ValueError("Unsupported or missing faithfulness JSONL metadata header")

        samples: list[FaithfulnessSample] = []
        seen_ids: set[str] = set()
        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or record.pop("record_type", None) != "sample":
                    raise ValueError("Expected a sample record")
                sample = FaithfulnessSample.model_validate(record)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                raise ValueError(
                    f"Invalid faithfulness sample at line {line_number}: {type(exc).__name__}"
                ) from exc
            if sample.sample_id in seen_ids:
                raise ValueError(f"Duplicate faithfulness sample ID: {sample.sample_id}")
            seen_ids.add(sample.sample_id)
            samples.append(sample)

    if not samples:
        raise ValueError("Faithfulness input export contains no answered samples")
    return header["metadata"], samples


async def evaluate_file(
    *,
    input_path: Path,
    output_path: Path,
    model: str | None = None,
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    """Run the metric sequentially and persist scores plus failure coverage."""

    metadata, samples = load_faithfulness_inputs(input_path)
    async with create_groq_ragas_judge(
        model=model,
        timeout_seconds=timeout_seconds,
        max_retries=0,
    ) as judge:
        metric = Faithfulness(llm=judge.llm)
        scores = await score_faithfulness_samples(samples, metric)

    status_counts = Counter(item.status for item in scores)
    valid_scores = [item.score for item in scores if item.status == "scored"]
    report = {
        "schema_version": "ragas-faithfulness-report-v1",
        "metric": "faithfulness",
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "provider": "groq",
        "judge_model": judge.model,
        "input_metadata": metadata,
        "input_sample_count": len(samples),
        "scored_count": len(valid_scores),
        "error_count": status_counts["error"],
        "invalid_score_count": status_counts["invalid_score"],
        "mean_faithfulness": (
            sum(value for value in valid_scores if value is not None) / len(valid_scores)
            if valid_scores
            else None
        ),
        "results": [item.model_dump(mode="json") for item in scores],
        "limitations": (
            "Faithfulness is an LLM-judged diagnostic over completed answers and "
            "the exact passages supplied to generation. Abstentions and pipeline "
            "errors are not scored. The score is not an independent factual gold "
            "label and must not be used to configure the production evidence gate."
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
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    args = parser.parse_args(argv)
    input_path = args.inputs if args.inputs.is_absolute() else ROOT / args.inputs
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    report = asyncio.run(
        evaluate_file(
            input_path=input_path,
            output_path=output_path,
            model=args.model,
            timeout_seconds=args.timeout_seconds,
        )
    )
    print(f"Metric: {report['metric']}")
    print(f"Judge model: {report['judge_model']}")
    print(f"Samples: {report['input_sample_count']}")
    print(f"Scored: {report['scored_count']}")
    print(f"Errors: {report['error_count']}")
    print(f"Invalid scores: {report['invalid_score_count']}")
    print(f"Mean faithfulness: {report['mean_faithfulness']}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()