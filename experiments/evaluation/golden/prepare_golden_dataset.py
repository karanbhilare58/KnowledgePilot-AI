"""Create a source-pinned, human-review template from evaluation dataset v4."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.evaluation.golden.dataset import write_golden_template

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = Path("experiments/retrieval/evaluation_dataset_v4.json")
DEFAULT_OUTPUT = Path(
    "experiments/evaluation/golden/runs/golden_rag_quality_v1.test.template.jsonl"
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--split",
        choices=("calibration", "test"),
        default="test",
        help="Create a review template for one split; never mix calibration and test rows",
    )
    args = parser.parse_args(argv)
    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    count = write_golden_template(
        dataset_path=dataset_path,
        output_path=output_path,
        split=args.split,
    )
    print(f"Source dataset: {dataset_path}")
    print(f"Split: {args.split}")
    print(f"Golden cases awaiting review: {count}")
    print(f"Review template: {output_path}")
    print("No reference answers or human approvals were generated.")


if __name__ == "__main__":
    main()