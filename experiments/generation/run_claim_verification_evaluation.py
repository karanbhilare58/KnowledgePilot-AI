"""Run the v1 claim-verification evaluation with Groq."""

import argparse
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from backend.generation.providers.groq import (
    DEFAULT_GROQ_MODEL,
    GroqChatCompletionProvider,
)
from backend.generation.schema import (
    AnswerClaim,
    EvidenceContext,
    EvidencePassage,
    GeneratedAnswer,
)
from backend.generation.semantic_verification import (
    LLMClaimEvidenceVerifier,
    validate_semantic_verification,
)

LABELS = ("supported", "contradicted", "insufficient")
DEFAULT_DATASET = Path("experiments/generation/claim_verification_v2.json")


def load_cases(path: Path) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("version")
    if (
        not isinstance(version, str)
        or re.fullmatch(r"claim-verification-v\d+", version) is None
        or not data.get("cases")
    ):
        raise ValueError("Expected a non-empty versioned claim-verification dataset")
    cases = data["cases"]
    if len(cases) > 50:
        raise ValueError("Current verifier contract supports at most 50 claims")
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs")
    if any(case["expected_verdict"] not in LABELS for case in cases):
        raise ValueError("Unexpected expected_verdict in dataset")
    return data, cases


def build_inputs(cases: list[dict]) -> tuple[GeneratedAnswer, EvidenceContext]:
    claims = []
    passages = []
    total_chars = 0
    rank = 1
    for case in cases:
        evidence_ids = []
        for evidence in case["evidence"]:
            passage_id = evidence["evidence_id"]
            passage_text = evidence["text"]
            if any(item.evidence_id == passage_id for item in passages):
                raise ValueError("Duplicate evidence ID: " + passage_id)
            passages.append(
                EvidencePassage(
                    evidence_id=passage_id,
                    rank=rank,
                    filename=case["source_path"],
                    citation=case["source_path"],
                    text=passage_text,
                )
            )
            evidence_ids.append(passage_id)
            total_chars += len(passage_text)
            rank += 1
        claims.append(AnswerClaim(text=case["claim"], evidence_ids=evidence_ids))
    answer = GeneratedAnswer(status="answered", claims=claims)
    context = EvidenceContext(
        question="Verify each claim using only the passages cited for that claim.",
        passages=passages,
        included_characters=total_chars,
        excluded_passages=0,
    )
    return answer, context


def metrics(rows: list[dict]) -> dict:
    confusion = {label: {pred: 0 for pred in LABELS} for label in LABELS}
    for row in rows:
        confusion[row["expected_verdict"]][row["predicted_verdict"]] += 1
    per_label = {}
    f1_values = []
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "support": sum(confusion[label].values()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_values.append(f1)
    correct = sum(row["correct"] for row in rows)
    return {
        "case_count": len(rows),
        "accuracy": correct / len(rows),
        "macro_f1": sum(f1_values) / len(f1_values),
        "confusion_matrix": confusion,
        "per_label": per_label,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--max-completion-tokens", type=int, default=6000)
    args = parser.parse_args()

    dataset, cases = load_cases(args.dataset)
    version_slug = dataset["version"].replace("-", "_")
    output_json = args.output_json or Path(
        f"experiments/generation/{version_slug}_results.json"
    )
    output_md = args.output_md or Path(
        f"experiments/generation/{version_slug}_results.md"
    )
    answer, context = build_inputs(cases)
    model = os.getenv("GROQ_VERIFIER_MODEL") or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    provider = GroqChatCompletionProvider(model=model)
    try:
        verifier = LLMClaimEvidenceVerifier(provider, max_completion_tokens=args.max_completion_tokens)
        result = verifier.verify(answer, context)
    finally:
        provider.close()

    decision = validate_semantic_verification(answer, context, result)
    if not decision.valid:
        raise RuntimeError("Invalid verifier response: " + "; ".join(decision.errors))

    rows = []
    checks_by_index = {check.claim_index: check for check in result.checks}
    for index, case in enumerate(cases, start=1):
        check = checks_by_index[index]
        rows.append({
            "case_id": case["id"],
            "category": case["category"],
            "source_path": case["source_path"],
            "claim": case["claim"],
            "expected_verdict": case["expected_verdict"],
            "predicted_verdict": check.verdict,
            "supporting_evidence_ids": check.supporting_evidence_ids,
            "rationale": check.rationale,
            "correct": check.verdict == case["expected_verdict"],
        })

    report = {
        "dataset_version": dataset["version"],
        "model": model,
        "provider": "groq",
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "metrics": metrics(rows),
        "results": rows,
        "label_limitations": dataset["label_policy"]["limitations"],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = report["metrics"]
    lines = [
        "# Claim-to-evidence verification evaluation",
        "",
        "Dataset: " + report["dataset_version"],
        "Model: " + model,
        "Run time UTC: " + report["run_timestamp_utc"],
        "Cases: " + str(summary["case_count"]),
        "Accuracy: {:.3f}".format(summary["accuracy"]),
        "Macro F1: {:.3f}".format(summary["macro_f1"]),
        "",
        "| Verdict | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in LABELS:
        item = summary["per_label"][label]
        lines.append("| {} | {} | {:.3f} | {:.3f} | {:.3f} |".format(
            label, item["support"], item["precision"], item["recall"], item["f1"]
        ))
    lines.extend([
        "",
        "Labels are project-authored provisional annotations, not independently human-validated gold judgments.",
        "A high score on this small suite does not prove production verifier reliability.",
        "",
        "## Incorrect cases",
        "",
    ])
    errors = [row for row in rows if not row["correct"]]
    for row in errors:
        lines.append("{}: expected {}, predicted {}. {}".format(
            row["case_id"], row["expected_verdict"], row["predicted_verdict"], row["rationale"]
        ))
    if not errors:
        lines.append("No incorrect cases.")
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Dataset: {} ({} cases)".format(dataset["version"], len(cases)))
    print(f"Model: {model}")
    print("Accuracy: {:.3f}".format(summary["accuracy"]))
    print("Macro F1: {:.3f}".format(summary["macro_f1"]))
    print(f"JSON report: {output_json}")
    print(f"Markdown report: {output_md}")


if __name__ == "__main__":
    main()
