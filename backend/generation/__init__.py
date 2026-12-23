"""Grounded answer-generation contracts, services, and provider interfaces."""

from backend.generation.citations import (
    CitationRenderingError,
    render_markdown_answer,
    validate_answer_citations,
)
from backend.generation.context import build_evidence_context
from backend.generation.parsing import StructuredOutputError, parse_generated_answer
from backend.generation.prompts import (
    GENERATED_ANSWER_JSON_SCHEMA,
    build_generation_messages,
)
from backend.generation.providers import (
    ChatCompletionProvider,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)
from backend.generation.query_refinement import (
    QUERY_REFINEMENT_JSON_SCHEMA,
    LLMQueryRefiner,
    QueryRefinementError,
    build_query_refinement_messages,
)
from backend.generation.question_evidence import (
    QUESTION_EVIDENCE_VERIFICATION_JSON_SCHEMA,
    LLMQuestionEvidenceVerifier,
    QuestionEvidenceSufficiencyDecision,
    QuestionEvidenceSufficiencyResult,
    QuestionEvidenceVerificationError,
    QuestionEvidenceVerifier,
    build_question_evidence_verification_messages,
    validate_question_evidence_sufficiency,
)
from backend.generation.schema import (
    AnswerClaim,
    CitationValidationReport,
    EvidenceContext,
    EvidencePassage,
    GeneratedAnswer,
)
from backend.generation.semantic_verification import (
    ClaimEvidenceCheck,
    ClaimEvidenceVerifier,
    LLMClaimEvidenceVerifier,
    SemanticVerificationDecision,
    SemanticVerificationError,
    SemanticVerificationResult,
    apply_semantic_verification,
    build_semantic_verification_messages,
    validate_semantic_verification,
)
from backend.generation.service import (
    AnswerGenerationResponse,
    AnswerGenerationService,
)

__all__ = [
    "GENERATED_ANSWER_JSON_SCHEMA",
    "QUERY_REFINEMENT_JSON_SCHEMA",
    "QUESTION_EVIDENCE_VERIFICATION_JSON_SCHEMA",
    "AnswerClaim",
    "AnswerGenerationResponse",
    "AnswerGenerationService",
    "ChatCompletionProvider",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "CitationRenderingError",
    "CitationValidationReport",
    "ClaimEvidenceCheck",
    "ClaimEvidenceVerifier",
    "EvidenceContext",
    "EvidencePassage",
    "GeneratedAnswer",
    "LLMClaimEvidenceVerifier",
    "LLMQueryRefiner",
    "LLMQuestionEvidenceVerifier",
    "QueryRefinementError",
    "QuestionEvidenceSufficiencyDecision",
    "QuestionEvidenceSufficiencyResult",
    "QuestionEvidenceVerificationError",
    "QuestionEvidenceVerifier",
    "SemanticVerificationDecision",
    "SemanticVerificationError",
    "SemanticVerificationResult",
    "StructuredOutputError",
    "apply_semantic_verification",
    "build_evidence_context",
    "build_generation_messages",
    "build_query_refinement_messages",
    "build_question_evidence_verification_messages",
    "build_semantic_verification_messages",
    "parse_generated_answer",
    "render_markdown_answer",
    "validate_answer_citations",
    "validate_question_evidence_sufficiency",
    "validate_semantic_verification",
]
