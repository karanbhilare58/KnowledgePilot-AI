import json
import re
from collections import Counter
from pathlib import Path

import pytest

LABELS = {"supported", "contradicted", "insufficient"}
ROOT = Path(__file__).resolve().parents[3]
DATASET_PATHS = [
    ROOT / "experiments/generation/claim_verification_v1.json",
    ROOT / "experiments/generation/claim_verification_v2.json",
]


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


@pytest.mark.parametrize("dataset_path", DATASET_PATHS)
def test_versioned_claim_verification_dataset_has_unique_cases_and_all_labels(
    dataset_path: Path,
):
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset["cases"]

    assert dataset["version"].startswith("claim-verification-v")
    assert len(cases) >= 30
    assert len({case["id"] for case in cases}) == len(cases)
    assert {case["expected_verdict"] for case in cases} == LABELS

    counts = Counter(case["expected_verdict"] for case in cases)
    assert all(count > 0 for count in counts.values())


@pytest.mark.parametrize("dataset_path", DATASET_PATHS)
def test_every_evaluation_evidence_excerpt_exists_in_its_pinned_source_snapshot(
    dataset_path: Path,
):
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    for case in dataset["cases"]:
        source_path = ROOT / case["source_path"]
        source = normalize_whitespace(source_path.read_text(encoding="utf-8"))
        assert source_path.is_file(), case["id"]
        assert case["claim"].strip(), case["id"]
        assert case["label_rationale"].strip(), case["id"]
        assert case["evidence"], case["id"]

        for evidence in case["evidence"]:
            excerpt = normalize_whitespace(evidence["text"])
            assert excerpt, case["id"]
            assert excerpt in source, (
                f"{case['id']} evidence excerpt is not present in "
                f"{case['source_path']}: {excerpt}"
            )


def test_v2_corrects_incomplete_evidence_and_re_adjudicates_ambiguous_cases():
    dataset = json.loads(DATASET_PATHS[1].read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in dataset["cases"]}

    assert cases["CV004"]["expected_verdict"] == "insufficient"
    assert "does not define" in cases["CV004"]["label_rationale"]
    cv004_evidence = " ".join(
        item["text"] for item in cases["CV004"]["evidence"]
    )
    assert "service_healthy" in cv004_evidence
    assert "service_started" in cv004_evidence

    assert cases["CV021"]["expected_verdict"] == "supported"
    assert 'sets ``task="query"``' in cases["CV021"]["evidence"][0]["text"]
    assert 'sets ``task="document"``' in cases["CV021"]["evidence"][0]["text"]

    assert cases["CV033"]["expected_verdict"] == "contradicted"
    assert "adds overhead to data manipulation operations" in (
        cases["CV033"]["evidence"][0]["text"]
    )
