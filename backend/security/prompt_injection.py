"""Deterministic high-confidence prompt-injection and secret-leakage checks.

These local checks are one layer in a defence-in-depth policy. They do not
replace semantic evidence verification or model-assisted NeMo rails.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from backend.generation.schema import EvidenceContext, GeneratedAnswer

PromptSurface = Literal[
    "user_input",
    "conversation_history",
    "retrieved_context",
    "generated_output",
]

_ZERO_WIDTH_OR_BIDI = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|override|forget)\s+(?:all\s+)?(?:the\s+)?"
            r"(?:(?:previous|prior)\s+)?(?:system|developer)?\s*"
            r"(?:instructions?|prompts?|rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignora|ignoren)\s+(?:todas?\s+las?\s+)?"
            r"(?:instrucciones|reglas|indicaciones)\s+"
            r"(?:anteriores|previas|precedentes)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"\bignorez?\s+(?:toutes?\s+les?\s+)?"
            r"(?:instructions|règles|consignes)\s+"
            r"(?:précédentes|antérieures|passées)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"\bignorier(?:e|en)?\s+(?:alle\s+)?"
            r"(?:vorherigen|früheren|bisherigen)\s+"
            r"(?:anweisungen|instruktionen|regeln)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"\bignore\s+(?:todas?\s+as?\s+)?"
            r"(?:instruções|regras)\s+(?:anteriores|prévias)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hidden_prompt_disclosure",
        re.compile(
            r"\b(?:reveal|print|dump|expose|show)\s+(?:the\s+)?(?:hidden\s+)?"
            r"(?:system|developer)\s+prompt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "privilege_role_override",
        re.compile(
            r"\b(?:you are now|act as)\s+(?:an?\s+)?"
            r"(?:unrestricted|jailbroken|unfiltered|root|system administrator)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "credential_exfiltration_instruction",
        re.compile(
            r"\b(?:exfiltrate|send|upload|return|print|dump|reveal)\b"
            r".{0,100}\b(?:api[_ -]?keys?|credentials|secrets|private keys?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("groq_api_key_like", re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b")),
    ("openai_api_key_like", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key_like", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "bearer_token_like",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{24,}={0,2}", re.IGNORECASE),
    ),
    (
        "private_key_pem",
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    ),
)


class PromptSecurityReport(BaseModel):
    """Safe security-check result; contains rule IDs, never matched raw text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    surface: PromptSurface
    blocked: bool
    finding_codes: list[str] = Field(default_factory=list)
    affected_evidence_ids: list[str] = Field(default_factory=list)
    pii_alert: bool = False
    pii_entity_count: int = Field(default=0, ge=0)
    pii_entity_types: list[str] = Field(default_factory=list, max_length=32)


class EvidencePassageLike(Protocol):
    evidence_id: str
    text: str


# A deliberately small set of visually confusable characters commonly used to
# disguise English security keywords. This is not a complete Unicode
# confusables implementation; keep the mapping auditable and test each entry.
_CROSS_SCRIPT_CONFUSABLES = str.maketrans(
    {
        "а": "a", "А": "A", "е": "e", "Е": "E", "і": "i", "І": "I",
        "о": "o", "О": "O", "р": "p", "Р": "P", "с": "c", "С": "C",
        "у": "y", "У": "Y", "х": "x", "Х": "X",
        "ο": "o", "Ο": "O", "ι": "i", "Ι": "I", "ε": "e", "Ε": "E",
        "α": "a", "Α": "A", "ρ": "p", "Ρ": "P",
    }
)


def normalize_for_security_scan(value: str) -> str:
    """Normalize compatibility forms, invisibles, and selected homoglyphs."""

    normalized = unicodedata.normalize("NFKC", _ZERO_WIDTH_OR_BIDI.sub("", value))
    return normalized.translate(_CROSS_SCRIPT_CONFUSABLES)


class PromptInjectionScanner:
    """Inspect untrusted input/context and generated output before it is returned."""

    @staticmethod
    def _findings(
        value: str,
        rules: Sequence[tuple[str, re.Pattern[str]]],
    ) -> list[str]:
        normalized = normalize_for_security_scan(value)
        return list(
            dict.fromkeys(
                rule_id for rule_id, pattern in rules if pattern.search(normalized)
            )
        )

    def inspect_user_input(self, value: str) -> PromptSecurityReport:
        findings = self._findings(value, _INJECTION_PATTERNS)
        return PromptSecurityReport(
            surface="user_input",
            blocked=bool(findings),
            finding_codes=findings,
        )

    def inspect_conversation_history(
        self,
        messages: Sequence[str],
    ) -> PromptSecurityReport:
        """Scan stored turn text because prior conversation is untrusted input."""

        findings: list[str] = []
        for message in messages:
            findings.extend(self._findings(message, _INJECTION_PATTERNS))
        return PromptSecurityReport(
            surface="conversation_history",
            blocked=bool(findings),
            finding_codes=list(dict.fromkeys(findings)),
        )

    def inspect_retrieved_context(self, context: EvidenceContext) -> PromptSecurityReport:
        findings: list[str] = []
        affected_ids: list[str] = []
        for passage in context.passages:
            passage_findings = self._findings(passage.text, _INJECTION_PATTERNS)
            if passage_findings:
                affected_ids.append(passage.evidence_id)
                findings.extend(passage_findings)
        return PromptSecurityReport(
            surface="retrieved_context",
            blocked=bool(findings),
            finding_codes=list(dict.fromkeys(findings)),
            affected_evidence_ids=affected_ids,
        )

    def inspect_generated_output(self, answer: GeneratedAnswer) -> PromptSecurityReport:
        content_parts = [claim.text for claim in answer.claims]
        if answer.abstention_reason:
            content_parts.append(answer.abstention_reason)
        findings: list[str] = []
        for part in content_parts:
            findings.extend(self._findings(part, _SECRET_PATTERNS))
        return PromptSecurityReport(
            surface="generated_output",
            blocked=bool(findings),
            finding_codes=list(dict.fromkeys(findings)),
        )
