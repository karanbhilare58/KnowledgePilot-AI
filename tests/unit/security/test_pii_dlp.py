"""Regression tests for the optional, process-isolated Presidio client."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.security.pii_dlp import (
    PiiDetectionReport,
    PiiDlpClient,
    PiiFinding,
    PiiRedactionResult,
)
from backend.security.pii_policy import PiiPolicyEngine

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PII_PYTHON = PROJECT_ROOT / ".venv-pii" / "bin" / "python"


@pytest.fixture(scope="module")
def pii_client():
    if not PII_PYTHON.is_file():
        pytest.skip("isolated .venv-pii is not installed")
    with PiiDlpClient(
        project_root=PROJECT_ROOT,
        startup_timeout_seconds=120,
        request_timeout_seconds=45,
    ) as client:
        yield client


def test_pii_finding_rejects_empty_or_reversed_spans() -> None:
    with pytest.raises(ValidationError):
        PiiFinding(entity_type="EMAIL_ADDRESS", start=8, end=8, score=0.9)

    with pytest.raises(ValidationError):
        PiiFinding(entity_type="EMAIL_ADDRESS", start=9, end=4, score=0.9)


def test_detection_report_requires_consistent_metadata() -> None:
    with pytest.raises(ValidationError):
        PiiDetectionReport(
            surface="standalone",
            entity_count=1,
            entity_types=[],
            findings=[],
        )


def test_redaction_flag_must_match_detection_result() -> None:
    report = PiiDetectionReport(
        surface="standalone",
        entity_count=0,
        entity_types=[],
        findings=[],
    )
    with pytest.raises(ValidationError):
        PiiRedactionResult(
            redacted_text="unchanged text",
            detection=report,
            redacted=True,
        )


def test_analyze_and_redact_synthetic_contact_details(pii_client: PiiDlpClient) -> None:
    sample = "Contact test.user@example.com at +1 415 555 0132 for a test."

    report = pii_client.analyze(sample, surface="standalone")
    result = pii_client.redact(sample, surface="standalone")

    assert report.entity_count >= 1
    assert "EMAIL_ADDRESS" in report.entity_types
    assert "test.user@example.com" not in str(report.model_dump())
    assert result.redacted is True
    assert "test.user@example.com" not in result.redacted_text
    assert "[EMAIL_ADDRESS]" in result.redacted_text


def test_non_pii_text_is_left_unchanged(pii_client: PiiDlpClient) -> None:
    sample = "A retrieval system ranks passages by their relevance to a query."

    report = pii_client.analyze(sample, surface="standalone")
    result = pii_client.redact(sample, surface="standalone")

    assert report.entity_count == 0
    assert result.redacted is False
    assert result.redacted_text == sample


def test_indian_pan_and_checksum_validated_aadhaar_recognizers(
    pii_client: PiiDlpClient,
) -> None:
    valid_synthetic_aadhaar = "234567890124"
    invalid_synthetic_aadhaar = "234567890125"

    valid_report = pii_client.analyze(
        f"PAN ABCDE1234F and Aadhaar {valid_synthetic_aadhaar}.",
        surface="standalone",
    )
    invalid_report = pii_client.analyze(
        f"Aadhaar {invalid_synthetic_aadhaar}.",
        surface="standalone",
    )

    assert "IN_PAN" in valid_report.entity_types
    assert "IN_AADHAAR" in valid_report.entity_types
    assert "IN_AADHAAR" not in invalid_report.entity_types


def test_oversized_input_is_rejected_before_worker_request(pii_client: PiiDlpClient) -> None:
    with pytest.raises(ValueError, match="100000-character safety limit"):
        pii_client.analyze("x" * 100_001)


def test_unknown_surface_is_rejected_before_worker_request(pii_client: PiiDlpClient) -> None:
    with pytest.raises(ValueError, match="Unsupported PII processing surface"):
        pii_client.analyze("harmless text", surface="unknown")  # type: ignore[arg-type]


def test_pii_worker_does_not_inherit_application_secrets(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeProcess:
        stdin = StringIO()
        stdout = StringIO(
            '{"ready":true,"engine":"presidio","version":"2.2.366",'
            '"model":"en_core_web_sm","supported_entities":[]}\n'
        )
        stderr = None

        @staticmethod
        def poll():
            return 0

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["environment"] = kwargs["env"]
        return FakeProcess()

    monkeypatch.setenv("GROQ_API_KEY", "must-not-be-inherited")
    monkeypatch.setenv("QDRANT_API_KEY", "must-not-be-inherited")
    monkeypatch.setenv("JWT_SECRET", "must-not-be-inherited")
    monkeypatch.setattr("backend.security.pii_dlp.subprocess.Popen", fake_popen)

    client = PiiDlpClient(project_root=PROJECT_ROOT)
    client.close()

    environment = captured["environment"]
    assert isinstance(environment, dict)
    assert "GROQ_API_KEY" not in environment
    assert "QDRANT_API_KEY" not in environment
    assert "JWT_SECRET" not in environment
    assert environment["OTEL_SDK_DISABLED"] == "true"


def test_pii_worker_handles_concurrent_requests_without_response_mixing(
    pii_client: PiiDlpClient,
) -> None:
    sample = "Contact concurrency.test@example.com for the synthetic test."
    with ThreadPoolExecutor(max_workers=4) as executor:
        reports = list(
            executor.map(
                lambda _index: pii_client.analyze(sample, surface="standalone"),
                range(16),
            )
        )

    assert len(reports) == 16
    assert all(report.surface == "standalone" for report in reports)
    assert all("EMAIL_ADDRESS" in report.entity_types for report in reports)


def test_worker_crash_fails_closed_and_a_fresh_worker_restarts() -> None:
    if not PII_PYTHON.is_file():
        pytest.skip("isolated .venv-pii is not installed")

    client = PiiDlpClient(project_root=PROJECT_ROOT, startup_timeout_seconds=120)
    try:
        client._process.terminate()
        client._process.wait(timeout=5)
        result = PiiPolicyEngine(client).process(
            "Synthetic worker crash test", surface="standalone"
        )
        assert result.decision.outcome == "scanner_error"
        assert result.decision.allowed is False
        assert result.output_text is None
    finally:
        client.close()

    with PiiDlpClient(project_root=PROJECT_ROOT, startup_timeout_seconds=120) as restarted:
        report = restarted.analyze(
            "Contact restart.test@example.com for the synthetic test.",
            surface="standalone",
        )
        assert "EMAIL_ADDRESS" in report.entity_types