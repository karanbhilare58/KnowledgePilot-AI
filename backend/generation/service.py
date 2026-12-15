"""Orchestration of retrieval, evidence gating, generation, and verification."""

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from backend.conversations.schema import ConversationMessage
from backend.generation.citations import validate_answer_citations
from backend.generation.context import build_evidence_context
from backend.generation.parsing import parse_generated_answer
from backend.generation.prompts import (
    GENERATED_ANSWER_JSON_SCHEMA,
    build_generation_messages,
)
from backend.generation.providers.base import (
    ChatCompletionProvider,
    ChatCompletionRequest,
)
from backend.generation.schema import (
    CitationValidationReport,
    EvidenceContext,
    GeneratedAnswer,
)
from backend.generation.semantic_verification import (
    ClaimEvidenceVerifier,
    SemanticVerificationDecision,
    SemanticVerificationResult,
    apply_semantic_verification,
    validate_semantic_verification,
)
from backend.retrieval.evidence_gate import (
    EvidenceGateDecision,
    EvidenceSufficiencyGate,
)
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse


class RetrievalService(Protocol):
    """Retrieval dependency required by the generation orchestrator."""

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Return ranked evidence under the request's filters."""


class AnswerGenerationResponse(BaseModel):
    """Traceable output from one end-to-end answer attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    retrieval: RetrievalResponse
    evidence_decision: EvidenceGateDecision
    answer: GeneratedAnswer
    evidence_context: EvidenceContext | None = None
    citation_validation: CitationValidationReport | None = None
    semantic_verification: SemanticVerificationResult | None = None
    semantic_decision: SemanticVerificationDecision | None = None
    provider: str | None = None
    model: str | None = None


class AnswerGenerationService:
    """Retrieve, gate, generate, then verify claims against cited evidence.

    When no gate is injected, a default uncalibrated EvidenceSufficiencyGate
    is created. That gate fails closed and prevents any provider request.
    When no claim verifier is configured, generated factual claims are withheld.
    Neither a gate threshold nor a semantic-verification provider is inferred.
    """

    def __init__(
        self,
        retriever: RetrievalService,
        provider: ChatCompletionProvider,
        *,
        claim_verifier: ClaimEvidenceVerifier | None = None,
        evidence_gate: EvidenceSufficiencyGate | None = None,
        max_passages: int = 8,
        max_characters: int = 12_000,
        temperature: float = 0.1,
        max_completion_tokens: int = 1_200,
    ) -> None:
        if max_passages < 1:
            raise ValueError("max_passages must be at least 1")
        if max_characters < 1:
            raise ValueError("max_characters must be at least 1")
        self.retriever = retriever
        self.provider = provider
        self.claim_verifier = claim_verifier
        self.evidence_gate = evidence_gate or EvidenceSufficiencyGate()
        self.max_passages = max_passages
        self.max_characters = max_characters
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens

    def answer(
        self,
        request: RetrievalRequest,
        *,
        conversation_history: Sequence[ConversationMessage] = (),
        current_question: str | None = None,
    ) -> AnswerGenerationResponse:
        """Run one bounded answer attempt with optional untrusted history context."""

        retrieval = self.retriever.retrieve(request)
        decision = self.evidence_gate.evaluate(retrieval)

        if not decision.can_generate_answer:
            return self._abstained_response(
                retrieval,
                decision,
                self._gate_abstention_reason(decision),
            )

        context = build_evidence_context(
            retrieval,
            max_passages=self.max_passages,
            max_characters=self.max_characters,
        )
        if current_question is not None:
            normalized_question = current_question.strip()
            if not normalized_question or len(normalized_question) > 2_000:
                raise ValueError(
                    "current_question must contain between 1 and 2000 characters"
                )
            context = context.model_copy(update={"question": normalized_question})
        if not context.passages:
            return self._abstained_response(
                retrieval,
                decision,
                "Retrieved results contained no usable evidence passages.",
                context=context,
            )

        provider_request = ChatCompletionRequest(
            messages=build_generation_messages(
                context,
                conversation_history=conversation_history,
                current_question=current_question or request.query,
            ),
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
            response_schema=GENERATED_ANSWER_JSON_SCHEMA,
            response_schema_name="knowledgepilot_answer",
            strict_json_schema=True,
        )
        completion = self.provider.complete(provider_request)
        generated_answer = parse_generated_answer(completion)
        citation_report = validate_answer_citations(generated_answer, context)

        if not citation_report.valid:
            generated_answer = GeneratedAnswer(
                status="abstained",
                claims=[],
                abstention_reason=(
                    "The generated answer referenced evidence outside the supplied "
                    "context. The answer was withheld."
                ),
            )
            return AnswerGenerationResponse(
                retrieval=retrieval,
                evidence_decision=decision,
                answer=generated_answer,
                evidence_context=context,
                citation_validation=citation_report,
                provider=completion.provider,
                model=completion.model,
            )

        if generated_answer.status == "abstained":
            return AnswerGenerationResponse(
                retrieval=retrieval,
                evidence_decision=decision,
                answer=generated_answer,
                evidence_context=context,
                citation_validation=citation_report,
                provider=completion.provider,
                model=completion.model,
            )

        if self.claim_verifier is None:
            withheld = GeneratedAnswer(
                status="abstained",
                claims=[],
                abstention_reason=(
                    "Semantic claim verification is not configured. The generated "
                    "claims were withheld rather than returned unverified."
                ),
            )
            return AnswerGenerationResponse(
                retrieval=retrieval,
                evidence_decision=decision,
                answer=withheld,
                evidence_context=context,
                citation_validation=citation_report,
                provider=completion.provider,
                model=completion.model,
            )

        semantic_result = self.claim_verifier.verify(generated_answer, context)
        semantic_decision = validate_semantic_verification(
            generated_answer,
            context,
            semantic_result,
        )
        verified_answer = apply_semantic_verification(
            generated_answer,
            context,
            semantic_result,
        )

        return AnswerGenerationResponse(
            retrieval=retrieval,
            evidence_decision=decision,
            answer=verified_answer,
            evidence_context=context,
            citation_validation=citation_report,
            semantic_verification=semantic_result,
            semantic_decision=semantic_decision,
            provider=completion.provider,
            model=completion.model,
        )

    @staticmethod
    def _gate_abstention_reason(decision: EvidenceGateDecision) -> str:
        reasons = {
            "no_candidates": (
                "No passages were retrieved from the indexed documents."
            ),
            "score_type_not_calibrated": (
                "The evidence sufficiency gate is not calibrated for this retrieval "
                "score type. Answer generation was blocked."
            ),
            "below_minimum_score": (
                "The retrieved evidence did not meet the configured sufficiency "
                "threshold. Answer generation was blocked."
            ),
            "meets_minimum_score": (
                "The evidence gate did not authorize answer generation."
            ),
        }
        return reasons[decision.reason]

    @classmethod
    def _abstained_response(
        cls,
        retrieval: RetrievalResponse,
        decision: EvidenceGateDecision,
        reason: str,
        *,
        context: EvidenceContext | None = None,
    ) -> AnswerGenerationResponse:
        return AnswerGenerationResponse(
            retrieval=retrieval,
            evidence_decision=decision,
            answer=GeneratedAnswer(
                status="abstained",
                claims=[],
                abstention_reason=reason,
            ),
            evidence_context=context,
        )
