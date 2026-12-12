"""Grounded answer-generation contracts, prompts, and provider interfaces."""

from backend.generation.citations import validate_answer_citations
from backend.generation.context import build_evidence_context
from backend.generation.parsing import StructuredOutputError, parse_generated_answer
from backend.generation.prompts import build_generation_messages
from backend.generation.providers import (
    ChatCompletionProvider,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)
from backend.generation.schema import (
    AnswerClaim,
    CitationValidationReport,
    EvidenceContext,
    EvidencePassage,
    GeneratedAnswer,
)

__all__ = [
    "AnswerClaim",
    "ChatCompletionProvider",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "CitationValidationReport",
    "EvidenceContext",
    "EvidencePassage",
    "GeneratedAnswer",
    "StructuredOutputError",
    "build_evidence_context",
    "build_generation_messages",
    "parse_generated_answer",
    "validate_answer_citations",
]
