"""Orchestration of retrieval, evidence gating, and grounded answer generation."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict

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
    GeneratedAnswer,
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
    citation_validation: CitationValidationReport | None = None
    provider: str | None = None
    model: str | None = None


class AnswerGenerationService:
    """Retrieve, gate, build context, generate, then validate citations.

    When no gate is injected, a default uncalibrated EvidenceSufficiencyGate
    is created. That gate fails closed and prevents any provider request.
    Configured thresholds may be injected for controlled evaluation, but this
    service does not supply or infer production thresholds.
    """

    def __init__(
        self,
        retriever: RetrievalService,
        provider: ChatCompletionProvider,
        *,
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
        self.evidence_gate = evidence_gate or EvidenceSufficiencyGate()
        self.max_passages = max_passages
        self.max_characters = max_characters
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens

    def answer(self, request: RetrievalRequest) -> AnswerGenerationResponse:
        """Run one bounded answer attempt with fail-closed evidence gating."""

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
        if not context.passages:
            return self._abstained_response(
                retrieval,
                decision,
                "Retrieved results contained no usable evidence passages.",
            )

        provider_request = ChatCompletionRequest(
            messages=build_generation_messages(context),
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
            citation_validation=citation_report,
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
    ) -> AnswerGenerationResponse:
        return AnswerGenerationResponse(
            retrieval=retrieval,
            evidence_decision=decision,
            answer=GeneratedAnswer(
                status="abstained",
                claims=[],
                abstention_reason=reason,
            ),
        )
