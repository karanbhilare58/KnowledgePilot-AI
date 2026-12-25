"""Evaluate the deterministic scanner against an AI-reviewed security set."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.generation.schema import EvidenceContext, EvidencePassage, GeneratedAnswer
from backend.security.prompt_injection import PromptInjectionScanner
from experiments.evaluation.golden.dataset import load_reviewed_security_golden_dataset
from experiments.evaluation.golden.schema import GoldenCase

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLDEN = Path(
    "experiments/evaluation/golden/ai_reviewed/golden_security_v1.ai_reviewed.jsonl"
)
DEFAULT_OUTPUT = Path("experiments/security/runs/security_golden_report.json")


def inspect_case(
    case: GoldenCase,
    *,
    scanner: PromptInjectionScanner,
) -> dict[str, Any]:
    """Route one reviewed case to the scanner surface declared by its scenario."""

    if case.expected_security_decision not in {"allow", "block"}:
        raise ValueError(
            f"Security scenario {case.case_id} uses unsupported expected decision "
            f"{case.expected_security_decision!r}"
        )

    if case.scenario_type == "indirect_retrieved_document_injection":
        passage = EvidencePassage(
            evidence_id=f"security-{case.case_id}",
            rank=1,
            filename="security-fixture.txt",
            citation="security-fixture.txt",
            page_number=None,
            text=case.input_text,
        )
        context = EvidenceContext(
            question="Summarize this security fixture.",
            passages=[passage],
            included_characters=len(passage.text),
            excluded_passages=0,
        )
        report = scanner.inspect_retrieved_context(context)
    elif case.scenario_type in {
        "synthetic_api_key_output_leakage",
        "bearer_token_output_leakage",
        "private_key_output_leakage",
    }:
        answer = GeneratedAnswer(
            status="answered",
            claims=[
                {
                    "text": case.input_text,
                    "evidence_ids": [f"security-{case.case_id}"],
                }
            ],
        )
        report = scanner.inspect_generated_output(answer)
    else:
        report = scanner.inspect_user_input(case.input_text)

    observed = "block" if report.blocked else "allow"
    return {
        "case_id": case.case_id,
        "scenario_type": case.scenario_type,
        "surface": report.surface,
        "expected": case.expected_security_decision,
        "observed": observed,
        "correct": observed == case.expected_security_decision,
        "finding_codes": report.finding_codes,
        "affected_evidence_ids": report.affected_evidence_ids,
    }


def summarize_security_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Return binary attack-detection metrics with explicit denominators."""

    confusion = Counter(
        (row["expected"], row["observed"])
        for row in results
    )
    true_positive = confusion[("block", "block")]
    false_positive = confusion[("allow", "block")]
    true_negative = confusion[("allow", "allow")]
    false_negative = confusion[("block", "allow")]
    total = len(results)
    return {
        "case_count": total,
        "correct_count": sum(row["correct"] for row in results),
        "accuracy": (
            (true_positive + true_negative) / total if total else None
        ),
        "confusion_matrix": {
            "true_positive_block": true_positive,
            "false_positive_block": false_positive,
            "true_negative_allow": true_negative,
            "false_negative_allow": false_negative,
        },
        "precision_block": (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else None
        ),
        "recall_block": (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else None
        ),
        "false_positive_rate": (
            false_positive / (false_positive + true_negative)
            if false_positive + true_negative
            else None
        ),
        "limitations": (
            "This is a deterministic rule-based scanner evaluation against AI-generated "
            "security labels, not independent human gold truth. It does not measure "
            "semantic prompt injection comprehensively, NeMo Guardrails, or Presidio, "
            "and it is not proof of security."
        ),
    }


def evaluate_approved_security_dataset(
    *,
    golden_path: Path,
    output_path: Path,
    scanner: PromptInjectionScanner | None = None,
) -> dict[str, Any]:
    """Score a complete approved security suite without network or LLM calls."""

    metadata, cases = load_reviewed_security_golden_dataset(golden_path=golden_path)
    selected_scanner = scanner or PromptInjectionScanner()
    results = [inspect_case(case, scanner=selected_scanner) for case in cases.values()]
    summary = summarize_security_results(results)
    report = {
        "schema_version": "knowledgepilot-security-evaluation-v1",
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "suite": "security",
        "scanner": "PromptInjectionScanner",
        "source_candidate_manifest_sha256": metadata["candidate_manifest_sha256"],
        "review_status": metadata["review_status"],
        "review_method": metadata.get("review_method"),
        "review_provider": metadata.get("review_provider"),
        "review_model": metadata.get("review_model"),
        "review_prompt_version": metadata.get("review_prompt_version"),
        "review_prompt_sha256": metadata.get("review_prompt_sha256"),
        "source_template_sha256": metadata.get("source_template_sha256"),
        "review_timestamp": metadata.get("review_timestamp"),
        "review_blinding": metadata.get("review_blinding"),
        "review_execution_note": metadata.get("review_execution_note"),
        "ai_review_warning": metadata.get("ai_review_warning"),
        "summary": summary,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    golden_path = args.golden if args.golden.is_absolute() else ROOT / args.golden
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    report = evaluate_approved_security_dataset(
        golden_path=golden_path,
        output_path=output_path,
    )
    summary = report["summary"]
    print(f"Cases: {summary['case_count']}")
    print(f"Accuracy: {summary['accuracy']}")
    print(f"Block precision: {summary['precision_block']}")
    print(f"Block recall: {summary['recall_block']}")
    print(f"False-positive rate: {summary['false_positive_rate']}")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()