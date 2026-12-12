"""Grounded answer-generation contracts and evidence utilities."""

from backend.generation.citations import validate_answer_citations
from backend.generation.context import build_evidence_context
from backend.generation.schema import (
    AnswerClaim,
    CitationValidationReport,
    EvidenceContext,
    EvidencePassage,
    GeneratedAnswer,
)

__all__ = [
    "AnswerClaim",
    "CitationValidationReport",
    "EvidenceContext",
    "EvidencePassage",
    "GeneratedAnswer",
    "build_evidence_context",
    "validate_answer_citations",
]
