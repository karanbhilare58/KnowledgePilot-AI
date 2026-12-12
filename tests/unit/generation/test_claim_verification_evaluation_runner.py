from pathlib import Path

from experiments.generation.run_claim_verification_evaluation import (
    build_inputs,
    load_cases,
    metrics,
)

DATASETS = [
    Path("experiments/generation/claim_verification_v1.json"),
    Path("experiments/generation/claim_verification_v2.json"),
]


def test_evaluation_runner_builds_aligned_claims_and_passages():
    for dataset_path in DATASETS:
        _, cases = load_cases(dataset_path)
        answer, context = build_inputs(cases)

        assert len(answer.claims) == len(cases)
        assert len(context.passages) == sum(
            len(case["evidence"]) for case in cases
        )
        assert context.included_characters == sum(
            len(passage.text) for passage in context.passages
        )
        assert all(
            set(claim.evidence_ids).issubset(
                {passage.evidence_id for passage in context.passages}
            )
            for claim in answer.claims
        )


def test_metrics_calculation_reports_accuracy_and_per_class_scores():
    rows = [
        {
            "expected_verdict": "supported",
            "predicted_verdict": "supported",
            "correct": True,
        },
        {
            "expected_verdict": "supported",
            "predicted_verdict": "insufficient",
            "correct": False,
        },
        {
            "expected_verdict": "contradicted",
            "predicted_verdict": "contradicted",
            "correct": True,
        },
        {
            "expected_verdict": "insufficient",
            "predicted_verdict": "insufficient",
            "correct": True,
        },
    ]

    result = metrics(rows)

    assert result["case_count"] == 4
    assert result["accuracy"] == 0.75
    assert 0 <= result["macro_f1"] <= 1
    assert result["per_label"]["supported"]["recall"] == 0.5
    assert result["confusion_matrix"]["supported"]["insufficient"] == 1
