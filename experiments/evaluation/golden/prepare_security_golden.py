"""Create a pending security template for the Golden AI reviewer."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.evaluation.golden.dataset import write_security_golden_template

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = Path(
    "experiments/evaluation/golden/runs/golden_security_v1.template.jsonl"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    count = write_security_golden_template(output_path=output_path)
    print(f"Security cases pending AI review: {count}")
    print(f"Review template: {output_path}")
    print("Candidate decisions are proposals; run run_ai_review.py to evaluate them.")


if __name__ == "__main__":
    main()