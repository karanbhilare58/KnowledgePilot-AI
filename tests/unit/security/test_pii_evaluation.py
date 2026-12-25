"""Unit tests for privacy-safe synthetic PII evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.security.pii_dlp import PiiDetectionReport, PiiFinding, PiiRedactionResult
from experiments.security.evaluate_pii_synthetic import (
    EvaluationCase,
    ExpectedEntity,
    evaluate_cases,
    load_cases,
)


class FakePiiClient:
    def analyze(self, text: str, *, surface="standalone"):
        findings = []
        for entity_type, value in (("EMAIL_ADDRESS", "fake@example.com"),):
            start = text.find(value)
            if start >= 0:
                findings.append(
                    PiiFinding(
                        entity_type=entity_type,
                        start=start,
                        end=start + len(value),
                        score=1.0,
                    )
                )
        return PiiDetectionReport(
            surface=surface,
            entity_count=len(findings),
            entity_types=sorted({finding.entity_type for finding in findings}),
            findings=findings,
        )

    def redact(self, text: str, *, surface="standalone"):
        detection = self.analyze(text, surface=surface)
        redacted_text = text.replace("fake@example.com", "[EMAIL_ADDRESS]")
        return PiiRedactionResult(
            redacted_text=redacted_text,
            detection=detection,
            redacted=detection.entity_count > 0,
        )


def test_load_cases_calculates_expected_spans_and_hash(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "case_id": "POS-1",
                "text": "Use fake@example.com.",
                "expected_entities": [
                    {"entity_type": "EMAIL_ADDRESS", "value": "fake@example.com"}
                ],
            }
        )
        + "\n"
        + json.dumps({"case_id": "NEG-1", "text": "Clean text.", "expected_entities": []})
        + "\n",
        encoding="utf-8",
    )

    cases, digest = load_cases(path)

    assert len(cases) == 2
    assert cases[0].expected_entities[0].start == 4
    assert cases[0].expected_entities[0].end == 20
    assert len(digest) == 64


@pytest.mark.parametrize(
    "text,expected_entities",
    [
        ("fake@example.com fake@example.com", [{"entity_type": "EMAIL_ADDRESS", "value": "fake@example.com"}]),
        ("no positive fixtures", []),
    ],
)
def test_load_cases_rejects_ambiguous_or_one_sided_dataset(
    tmp_path: Path, text: str, expected_entities: list[dict[str, str]]
) -> None:
    path = tmp_path / "cases.jsonl"
    rows = [
        {"case_id": "CASE-1", "text": text, "expected_entities": expected_entities},
        {"case_id": "CASE-2", "text": "Another clean case", "expected_entities": []},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_cases(path)


def test_evaluation_reports_exact_metrics_without_raw_fixture_values() -> None:
    positive_text = "Contact fake@example.com."
    cases = [
        EvaluationCase(
            case_id="POS-1",
            text=positive_text,
            expected_entities=(
                ExpectedEntity("EMAIL_ADDRESS", "fake@example.com", 8, 24),
            ),
        ),
        EvaluationCase(case_id="NEG-1", text="Clean technical text.", expected_entities=()),
    ]

    report = evaluate_cases(cases, FakePiiClient(), dataset_sha256="a" * 64)

    assert report["metrics"]["entity_exact_match"]["f1"] == 1.0
    assert report["metrics"]["clean_case_false_positive_rate"] == 0.0
    assert report["metrics"]["redaction_expected_value_removal_rate"] == 1.0
    assert "fake@example.com" not in json.dumps(report)
