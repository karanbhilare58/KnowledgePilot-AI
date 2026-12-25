"""Tests for the per-surface PII policy decision engine."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.security.pii_dlp import (
    PiiDetectionReport,
    PiiFinding,
    PiiRedactionResult,
)
from backend.security.pii_policy import (
    PiiPolicyConfig,
    PiiPolicyEngine,
    PiiPolicyResult,
)


class FakePiiProvider:
    def __init__(
        self,
        *,
        detected: bool = True,
        fail_analyze: bool = False,
        fail_redact: bool = False,
        mismatched_surface: bool = False,
        unchanged_redaction: bool = False,
    ) -> None:
        self.detected = detected
        self.fail_analyze = fail_analyze
        self.fail_redact = fail_redact
        self.mismatched_surface = mismatched_surface
        self.unchanged_redaction = unchanged_redaction
        self.analyze_calls = 0
        self.redact_calls = 0

    def _report(self, surface: str) -> PiiDetectionReport:
        report_surface = "standalone" if self.mismatched_surface else surface
        findings = (
            [PiiFinding(entity_type="EMAIL_ADDRESS", start=0, end=4, score=0.99)]
            if self.detected
            else []
        )
        return PiiDetectionReport(
            surface=report_surface,
            entity_count=len(findings),
            entity_types=sorted({finding.entity_type for finding in findings}),
            findings=findings,
        )

    def analyze(self, text: str, *, surface: str = "standalone") -> PiiDetectionReport:
        self.analyze_calls += 1
        if self.fail_analyze:
            raise RuntimeError(f"scanner failure involving {text}")
        return self._report(surface)

    def redact(self, text: str, *, surface: str = "standalone") -> PiiRedactionResult:
        self.redact_calls += 1
        if self.fail_redact:
            raise RuntimeError(f"redactor failure involving {text}")
        report = self._report(surface)
        redacted_text = text if self.unchanged_redaction or not self.detected else "[EMAIL_ADDRESS]"
        return PiiRedactionResult(
            redacted_text=redacted_text,
            detection=report,
            redacted=self.detected,
        )


def test_default_policy_blocks_detected_pii() -> None:
    provider = FakePiiProvider()
    result = PiiPolicyEngine(provider).process("synthetic input", surface="user_input")

    assert result.decision.action == "block"
    assert result.decision.outcome == "blocked"
    assert result.decision.allowed is False
    assert result.output_text is None
    assert provider.analyze_calls == 1


def test_engine_uses_immutable_snapshot_of_policy_config() -> None:
    config = PiiPolicyConfig(
        default_action="allow",
        surface_actions={"user_input": "block"},
    )
    engine = PiiPolicyEngine(FakePiiProvider(), config)
    config.surface_actions["user_input"] = "allow"

    result = engine.process("synthetic input", surface="user_input")

    assert result.decision.action == "block"
    assert result.decision.outcome == "blocked"


def test_policy_config_rejects_unknown_actions_and_surfaces() -> None:
    with pytest.raises(ValidationError):
        PiiPolicyConfig(default_action="ignore")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PiiPolicyConfig(surface_actions={"unknown": "block"})  # type: ignore[dict-item]


def test_clean_text_passes_unchanged_under_default_block_policy() -> None:
    provider = FakePiiProvider(detected=False)
    result = PiiPolicyEngine(provider).process("clean text", surface="retrieved_context")

    assert result.decision.outcome == "clean"
    assert result.decision.allowed is True
    assert result.output_text == "clean text"


def test_allow_action_preserves_input_but_still_detects_pii() -> None:
    provider = FakePiiProvider()
    engine = PiiPolicyEngine(provider, PiiPolicyConfig(default_action="allow"))
    result = engine.process("synthetic input", surface="user_input")

    assert result.decision.outcome == "allowed"
    assert result.decision.alert is False
    assert result.output_text == "synthetic input"
    assert provider.analyze_calls == 1


def test_alert_action_allows_input_and_sets_alert_metadata() -> None:
    provider = FakePiiProvider()
    engine = PiiPolicyEngine(provider, PiiPolicyConfig(default_action="alert"))
    result = engine.process("synthetic input", surface="document_ingestion")

    assert result.decision.outcome == "alerted"
    assert result.decision.alert is True
    assert result.output_text == "synthetic input"


def test_redact_action_returns_transformed_text_without_double_analysis() -> None:
    provider = FakePiiProvider()
    engine = PiiPolicyEngine(
        provider,
        PiiPolicyConfig(surface_actions={"generated_output": "redact"}),
    )
    result = engine.process("synthetic input", surface="generated_output")

    assert result.decision.outcome == "redacted"
    assert result.output_text == "[EMAIL_ADDRESS]"
    assert provider.redact_calls == 1
    assert provider.analyze_calls == 0


def test_surface_override_takes_precedence_over_default_action() -> None:
    config = PiiPolicyConfig(
        default_action="allow",
        surface_actions={"retrieved_context": "block"},
    )
    result = PiiPolicyEngine(FakePiiProvider(), config).process(
        "synthetic input", surface="retrieved_context"
    )

    assert result.decision.action == "block"
    assert result.decision.outcome == "blocked"


@pytest.mark.parametrize("action", ["allow", "alert", "redact", "block"])
def test_scanner_failure_always_fails_closed(action: str) -> None:
    provider = FakePiiProvider(fail_analyze=True, fail_redact=True)
    engine = PiiPolicyEngine(provider, PiiPolicyConfig(default_action=action))  # type: ignore[arg-type]
    result = engine.process("sensitive synthetic input", surface="user_input")

    assert result.decision.outcome == "scanner_error"
    assert result.decision.allowed is False
    assert result.decision.error_type == "RuntimeError"
    assert result.output_text is None
    assert "sensitive synthetic input" not in str(result.model_dump())


def test_redactor_that_does_not_change_detected_content_fails_closed() -> None:
    provider = FakePiiProvider(unchanged_redaction=True)
    engine = PiiPolicyEngine(provider, PiiPolicyConfig(default_action="redact"))
    result = engine.process("synthetic input", surface="user_input")

    assert result.decision.outcome == "scanner_error"
    assert result.decision.reason_code == "pii_scanner_unavailable"
    assert result.output_text is None


def test_provider_surface_mismatch_fails_closed() -> None:
    provider = FakePiiProvider(mismatched_surface=True)
    result = PiiPolicyEngine(provider).process("synthetic input", surface="user_input")

    assert result.decision.outcome == "scanner_error"
    assert result.output_text is None


def test_invalid_surface_and_oversized_input_are_rejected() -> None:
    engine = PiiPolicyEngine(FakePiiProvider())
    with pytest.raises(ValueError, match="Unsupported PII policy surface"):
        engine.process("synthetic input", surface="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="100000-character safety limit"):
        engine.process("x" * 100_001, surface="standalone")


def test_result_model_prevents_text_on_blocked_decision() -> None:
    result = PiiPolicyEngine(FakePiiProvider()).process(
        "synthetic input", surface="user_input"
    )
    with pytest.raises(ValidationError):
        PiiPolicyResult(decision=result.decision, output_text="must not pass")