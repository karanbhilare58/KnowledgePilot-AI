"""Per-surface policy decisions for optional PII detection and redaction.

The policy engine is deliberately separate from the generation service. A
caller must explicitly construct it and pass its result to a downstream stage;
this module never mutates prompts, evidence or stored documents implicitly.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Literal, Protocol, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.security.pii_dlp import (
    PiiDetectionReport,
    PiiRedactionResult,
    PiiSurface,
)

PiiAction = Literal["allow", "redact", "block", "alert"]
PiiOutcome = Literal[
    "clean",
    "allowed",
    "alerted",
    "redacted",
    "blocked",
    "scanner_error",
]
_PII_SURFACES = frozenset(get_args(PiiSurface))


class PiiDlpProvider(Protocol):
    """Small interface implemented by the isolated Presidio client and tests."""

    def analyze(
        self, text: str, *, surface: PiiSurface = "standalone"
    ) -> PiiDetectionReport: ...

    def redact(
        self, text: str, *, surface: PiiSurface = "standalone"
    ) -> PiiRedactionResult: ...


class PiiPolicyConfig(BaseModel):
    """Policy for what to do when PII is found on each RAG processing surface.

    The default is fail-closed (`block`) on every surface. Surface-specific
    overrides are explicit and do not enable the engine in the application.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_action: PiiAction = "block"
    surface_actions: dict[PiiSurface, PiiAction] = Field(default_factory=dict)

    def action_for(self, surface: PiiSurface) -> PiiAction:
        return self.surface_actions.get(surface, self.default_action)


class PiiPolicyDecision(BaseModel):
    """Log-safe policy metadata; it never contains the input or matched PII."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    surface: PiiSurface
    action: PiiAction
    outcome: PiiOutcome
    allowed: bool
    alert: bool = False
    detection: PiiDetectionReport | None = None
    reason_code: Literal[
        "pii_not_detected",
        "pii_detected_allowed",
        "pii_detected_alert",
        "pii_detected_redacted",
        "pii_detected_blocked",
        "pii_scanner_unavailable",
    ]
    error_type: str | None = Field(default=None, max_length=80)

    @model_validator(mode="after")
    def validate_decision(self) -> PiiPolicyDecision:
        has_pii = self.detection is not None and self.detection.entity_count > 0
        if self.outcome != "scanner_error":
            if self.detection is None or self.detection.surface != self.surface:
                raise ValueError("policy decisions require matching detection metadata")
            expected_reasons = {
                "clean": "pii_not_detected",
                "allowed": "pii_detected_allowed",
                "alerted": "pii_detected_alert",
                "redacted": "pii_detected_redacted",
                "blocked": "pii_detected_blocked",
            }
            if self.reason_code != expected_reasons[self.outcome]:
                raise ValueError("reason_code does not match the policy outcome")
        if self.outcome == "clean":
            if self.allowed is not True or self.alert or has_pii:
                raise ValueError("clean decisions must allow text with no PII findings")
        elif self.outcome == "allowed":
            if self.action != "allow" or not self.allowed or self.alert or not has_pii:
                raise ValueError("allowed outcome requires detected PII and allow action")
        elif self.outcome == "alerted":
            if self.action != "alert" or not self.allowed or not self.alert or not has_pii:
                raise ValueError("alerted outcome requires detected PII and alert action")
        elif self.outcome == "redacted":
            if self.action != "redact" or not self.allowed or self.alert or not has_pii:
                raise ValueError("redacted outcome requires detected PII and redact action")
        elif self.outcome == "blocked":
            if self.action != "block" or self.allowed or self.alert or not has_pii:
                raise ValueError("blocked outcome requires detected PII and block action")
        elif self.outcome == "scanner_error" and (
            self.allowed
            or self.alert
            or self.detection is not None
            or self.reason_code != "pii_scanner_unavailable"
            or not self.error_type
        ):
            raise ValueError("scanner errors must fail closed with an error type")
        if self.outcome != "scanner_error" and self.error_type is not None:
            raise ValueError("error_type is only valid for scanner_error outcomes")
        return self


class PiiPolicyResult(BaseModel):
    """Decision plus the text to pass onward; never log `output_text`.

    For allow/alert outcomes this contains the original input. For redact it
    contains the transformed copy. Block and scanner-error outcomes contain
    no text so callers cannot accidentally continue processing it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: PiiPolicyDecision
    output_text: str | None = None

    @model_validator(mode="after")
    def validate_output(self) -> PiiPolicyResult:
        should_have_text = self.decision.allowed
        if should_have_text != (self.output_text is not None):
            raise ValueError("output_text must be present exactly when the decision allows processing")
        if self.decision.outcome == "redacted" and self.output_text is None:
            raise ValueError("redacted decisions require transformed output text")
        return self


class PiiPolicyEngine:
    """Apply a surface-specific policy using an injected PII detector.

    Scanner failures always fail closed, regardless of the configured action.
    The caller decides where in its own pipeline to apply the returned text.
    """

    def __init__(
        self,
        provider: PiiDlpProvider,
        config: PiiPolicyConfig | None = None,
    ) -> None:
        self.provider = provider
        selected_config = config or PiiPolicyConfig()
        self._default_action = selected_config.default_action
        # Snapshot the policy at construction so later mutation of a caller's
        # source dictionary cannot weaken an already-created engine.
        self._surface_actions = MappingProxyType(dict(selected_config.surface_actions))

    def action_for(self, surface: PiiSurface) -> PiiAction:
        """Return the immutable, effective action configured for a surface."""

        if not isinstance(surface, str) or surface not in _PII_SURFACES:
            raise ValueError("Unsupported PII policy surface")
        return self._surface_actions.get(surface, self._default_action)

    def process(self, text: str, *, surface: PiiSurface) -> PiiPolicyResult:
        """Evaluate text and return a safe-to-log decision plus optional payload."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("PII policy input must be a non-empty string")
        if len(text) > 100_000:
            raise ValueError("PII policy input exceeds the 100000-character safety limit")
        action = self.action_for(surface)
        try:
            if action == "redact":
                redaction = self.provider.redact(text, surface=surface)
                detection = redaction.detection
                if detection.surface != surface:
                    raise ValueError("PII provider returned a mismatched surface")
                if detection.entity_count > 0:
                    if not redaction.redacted or not redaction.redacted_text.strip():
                        raise ValueError("PII provider returned an invalid redaction result")
                    if redaction.redacted_text == text:
                        raise ValueError("PII provider did not transform detected PII")
                    decision = PiiPolicyDecision(
                        surface=surface,
                        action=action,
                        outcome="redacted",
                        allowed=True,
                        detection=detection,
                        reason_code="pii_detected_redacted",
                    )
                    return PiiPolicyResult(decision=decision, output_text=redaction.redacted_text)
            else:
                detection = self.provider.analyze(text, surface=surface)
                if detection.surface != surface:
                    raise ValueError("PII provider returned a mismatched surface")

            if detection.entity_count == 0:
                decision = PiiPolicyDecision(
                    surface=surface,
                    action=action,
                    outcome="clean",
                    allowed=True,
                    detection=detection,
                    reason_code="pii_not_detected",
                )
                return PiiPolicyResult(decision=decision, output_text=text)

            if action == "allow":
                outcome: PiiOutcome = "allowed"
                reason_code = "pii_detected_allowed"
                allowed = True
                alert = False
                output_text: str | None = text
            elif action == "alert":
                outcome = "alerted"
                reason_code = "pii_detected_alert"
                allowed = True
                alert = True
                output_text = text
            else:
                outcome = "blocked"
                reason_code = "pii_detected_blocked"
                allowed = False
                alert = False
                output_text = None

            decision = PiiPolicyDecision(
                surface=surface,
                action=action,
                outcome=outcome,
                allowed=allowed,
                alert=alert,
                detection=detection,
                reason_code=reason_code,
            )
            return PiiPolicyResult(decision=decision, output_text=output_text)
        except Exception as exc:  # noqa: BLE001 - scanner errors must fail closed
            decision = PiiPolicyDecision(
                surface=surface,
                action=action,
                outcome="scanner_error",
                allowed=False,
                detection=None,
                reason_code="pii_scanner_unavailable",
                error_type=type(exc).__name__,
            )
            return PiiPolicyResult(decision=decision, output_text=None)