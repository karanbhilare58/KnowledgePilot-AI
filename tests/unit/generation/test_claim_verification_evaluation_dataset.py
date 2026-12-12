import json
import re
from collections import Counter
from pathlib import Path

LABELS = {"supported", "contradicted", "insufficient"}
ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = ROOT / "experiments/generation/claim_verification_v1.json"


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def test_versioned_claim_verification_dataset_has_unique_cases_and_all_labels():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset["cases"]

    assert dataset["version"] == "claim-verification-v1"
    assert len(cases) >= 30
    assert len({case["id"] for case in cases}) == len(cases)
    assert {case["expected_verdict"] for case in cases} == LABELS

    counts = Counter(case["expected_verdict"] for case in cases)
    assert all(count > 0 for count in counts.values())


def test_every_evaluation_evidence_excerpt_exists_in_its_pinned_source_snapshot():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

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
