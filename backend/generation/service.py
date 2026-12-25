"""Orchestration of retrieval, evidence gating, generation, and verification."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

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
    ChatCompletionResponse,
)
from backend.generation.question_evidence import (
    QuestionEvidenceSufficiencyDecision,
    QuestionEvidenceSufficiencyResult,
    QuestionEvidenceVerifier,
    validate_question_evidence_sufficiency,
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
from backend.security.pii_dlp import PiiSurface
from backend.security.pii_policy import PiiPolicyEngine
from backend.security.prompt_injection import (
    PromptInjectionScanner,
    PromptSecurityReport,
)

MAX_STREAM_RESPONSE_CHARACTERS = 100_000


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
    question_evidence_verification: QuestionEvidenceSufficiencyResult | None = None
    question_evidence_decision: QuestionEvidenceSufficiencyDecision | None = None
    security_reports: list[PromptSecurityReport] = Field(default_factory=list)
    safe_question: str | None = None
    provider: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class AnswerGenerationEvent:
    """Safe progress event; generated text is never included before checks pass."""

    event: str
    data: dict[str, object] = field(default_factory=dict)
    response: AnswerGenerationResponse | None = None


class AnswerGenerationService:
    """Retrieve, gate, verify question sufficiency, generate, then verify claims.

    When no gate is injected, a default uncalibrated EvidenceSufficiencyGate
    is created. That gate fails closed and prevents any provider request.
    When no question-evidence verifier is configured, generation also fails
    closed after the score gate; retrieval similarity is not entailment.
    When no claim verifier is configured, generated factual claims are withheld.
    No gate threshold or verifier is inferred.
    """

    def __init__(
        self,
        retriever: RetrievalService,
        provider: ChatCompletionProvider,
        *,
        claim_verifier: ClaimEvidenceVerifier | None = None,
        question_evidence_verifier: QuestionEvidenceVerifier | None = None,
        evidence_gate: EvidenceSufficiencyGate | None = None,
        max_passages: int = 8,
        max_characters: int = 12_000,
        temperature: float = 0.1,
        max_completion_tokens: int = 1_200,
        prompt_security_scanner: PromptInjectionScanner | None = None,
        pii_policy_engine: PiiPolicyEngine | None = None,
    ) -> None:
        if max_passages < 1:
            raise ValueError("max_passages must be at least 1")
        if max_characters < 1:
            raise ValueError("max_characters must be at least 1")
        self.retriever = retriever
        self.provider = provider
        self.claim_verifier = claim_verifier
        self.question_evidence_verifier = question_evidence_verifier
        self.evidence_gate = evidence_gate or EvidenceSufficiencyGate()
        self.max_passages = max_passages
        self.max_characters = max_characters
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.prompt_security_scanner = prompt_security_scanner or PromptInjectionScanner()
        self.pii_policy_engine = pii_policy_engine

    def _apply_pii_text(
        self,
        text: str,
        *,
        surface: PiiSurface,
    ) -> tuple[str | None, PromptSecurityReport | None, bool]:
        """Apply optional PII policy and convert its result to safe report metadata."""

        if self.pii_policy_engine is None:
            return text, None, False
        result = self.pii_policy_engine.process(text, surface=surface)
        decision = result.decision
        if decision.outcome == "clean":
            return result.output_text, None, False
        report = PromptSecurityReport(
            surface=surface,
            blocked=not decision.allowed,
            finding_codes=[decision.reason_code],
            pii_alert=decision.alert,
            pii_entity_count=(
                decision.detection.entity_count
                if decision.alert and decision.detection is not None
                else 0
            ),
            pii_entity_types=(
                decision.detection.entity_types
                if decision.alert and decision.detection is not None
                else []
            ),
        )
        return result.output_text, report, not decision.allowed

    def _apply_pii_history(
        self,
        messages: Sequence[ConversationMessage],
    ) -> tuple[list[ConversationMessage], list[PromptSecurityReport], bool]:
        safe_messages: list[ConversationMessage] = []
        reports: list[PromptSecurityReport] = []
        for message in messages:
            content, report, blocked = self._apply_pii_text(
                message.content, surface="conversation_history"
            )
            if report is not None:
                reports.append(report)
            if blocked or content is None:
                return safe_messages, reports, True
            safe_messages.append(message.model_copy(update={"content": content}))
        return safe_messages, reports, False

    def _apply_pii_retrieval(
        self,
        retrieval: RetrievalResponse,
    ) -> tuple[RetrievalResponse | None, list[PromptSecurityReport], bool]:
        safe_hits = []
        reports: list[PromptSecurityReport] = []
        for hit in retrieval.results:
            content, report, blocked = self._apply_pii_text(
                hit.text, surface="retrieved_context"
            )
            if report is not None:
                report = report.model_copy(update={
                    "affected_evidence_ids": (
                        [hit.chunk_id] if report.finding_codes else []
                    )
                })
                reports.append(report)
            if blocked or content is None:
                return None, reports, True
            safe_hits.append(hit.model_copy(update={"text": content}))
        return retrieval.model_copy(update={"results": safe_hits}), reports, False

    def _apply_pii_answer(
        self,
        answer: GeneratedAnswer,
    ) -> tuple[GeneratedAnswer | None, list[PromptSecurityReport], bool]:
        reports: list[PromptSecurityReport] = []
        safe_claims = []
        for claim in answer.claims:
            content, report, blocked = self._apply_pii_text(
                claim.text, surface="generated_output"
            )
            if report is not None:
                reports.append(report)
            if blocked or content is None:
                return None, reports, True
            safe_claims.append(claim.model_copy(update={"text": content}))
        abstention_reason = answer.abstention_reason
        if abstention_reason is not None:
            reason, report, blocked = self._apply_pii_text(
                abstention_reason, surface="generated_output"
            )
            if report is not None:
                reports.append(report)
            if blocked or reason is None:
                return None, reports, True
            abstention_reason = reason
        try:
            safe_answer = GeneratedAnswer.model_validate(
                {
                    **answer.model_dump(),
                    "claims": [claim.model_dump() for claim in safe_claims],
                    "abstention_reason": abstention_reason,
                }
            )
        except ValueError:
            reports.append(
                PromptSecurityReport(
                    surface="generated_output",
                    blocked=True,
                    finding_codes=["pii_redaction_exceeds_output_limits"],
                )
            )
            return None, reports, True
        return safe_answer, reports, False

    def answer(
        self,
        request: RetrievalRequest,
        *,
        conversation_history: Sequence[ConversationMessage] = (),
        current_question: str | None = None,
    ) -> AnswerGenerationResponse:
        """Run one bounded answer attempt with optional untrusted history context."""

        question_source = request.query if current_question is None else current_question
        normalized_question = question_source.strip()
        if not normalized_question or len(normalized_question) > 2_000:
            raise ValueError(
                "The answer question must contain between 1 and 2000 characters"
            )

        safe_question: str | None = None
        safe_history: Sequence[ConversationMessage] = conversation_history
        pii_reports: list[PromptSecurityReport] = []
        if self.pii_policy_engine is not None:
            processed_question, pii_report, pii_blocked = self._apply_pii_text(
                normalized_question, surface="user_input"
            )
            if pii_report is not None:
                pii_reports.append(pii_report)
            if processed_question is not None and len(processed_question) > 2_000:
                pii_reports.append(
                    PromptSecurityReport(
                        surface="user_input",
                        blocked=True,
                        finding_codes=["pii_redaction_exceeds_query_limit"],
                    )
                )
                processed_question = None
                pii_blocked = True
            safe_question = processed_question or "[USER_INPUT_WITHHELD_BY_PII_POLICY]"
            if pii_blocked or processed_question is None:
                retrieval = RetrievalResponse(query=safe_question, result_count=0, results=[])
                decision = self.evidence_gate.evaluate(retrieval)
                return self._abstained_response(
                    retrieval,
                    decision,
                    "The request was blocked by the personal-data policy.",
                    security_reports=pii_reports,
                    safe_question=safe_question,
                )
            normalized_question = processed_question
            if request.query == question_source:
                request = request.model_copy(update={"query": processed_question})
            else:
                safe_query, query_report, query_blocked = self._apply_pii_text(
                    request.query, surface="user_input"
                )
                if query_report is not None:
                    pii_reports.append(query_report)
                if safe_query is not None and len(safe_query) > 2_000:
                    pii_reports.append(
                        PromptSecurityReport(
                            surface="user_input",
                            blocked=True,
                            finding_codes=["pii_redaction_exceeds_query_limit"],
                        )
                    )
                    safe_query = None
                    query_blocked = True
                if query_blocked or safe_query is None:
                    retrieval = RetrievalResponse(query=safe_question, result_count=0, results=[])
                    decision = self.evidence_gate.evaluate(retrieval)
                    return self._abstained_response(
                        retrieval,
                        decision,
                        "The retrieval query was blocked by the personal-data policy.",
                        security_reports=pii_reports,
                        safe_question=safe_question,
                    )
                request = request.model_copy(update={"query": safe_query})
            safe_history_list, history_pii_reports, history_pii_blocked = (
                self._apply_pii_history(conversation_history)
            )
            pii_reports.extend(history_pii_reports)
            if history_pii_blocked:
                retrieval = RetrievalResponse(query=safe_question, result_count=0, results=[])
                decision = self.evidence_gate.evaluate(retrieval)
                return self._abstained_response(
                    retrieval,
                    decision,
                    "Conversation history was blocked by the personal-data policy.",
                    security_reports=pii_reports,
                    safe_question=safe_question,
                )
            safe_history = safe_history_list

        input_security = self.prompt_security_scanner.inspect_user_input(
            normalized_question
        )
        security_reports = [*pii_reports, input_security]
        if input_security.blocked:
            retrieval = RetrievalResponse(
                query=normalized_question,
                result_count=0,
                results=[],
            )
            decision = self.evidence_gate.evaluate(retrieval)
            return self._abstained_response(
                retrieval,
                decision,
                "The request was blocked by the prompt-injection security policy.",
                security_reports=security_reports,
                safe_question=safe_question,
            )

        if safe_history:
            history_security = self.prompt_security_scanner.inspect_conversation_history(
                [message.content for message in safe_history]
            )
            security_reports.append(history_security)
            if history_security.blocked:
                retrieval = RetrievalResponse(
                    query=normalized_question,
                    result_count=0,
                    results=[],
                )
                decision = self.evidence_gate.evaluate(retrieval)
                return self._abstained_response(
                    retrieval,
                    decision,
                    "Conversation history contained instruction-like content and was withheld.",
                    security_reports=security_reports,
                    safe_question=safe_question,
                )

        retrieval = self.retriever.retrieve(request)
        retrieval, retrieval_pii_reports, retrieval_pii_blocked = (
            self._apply_pii_retrieval(retrieval)
        )
        security_reports.extend(retrieval_pii_reports)
        if retrieval_pii_blocked or retrieval is None:
            safe_retrieval = RetrievalResponse(
                query=normalized_question,
                result_count=0,
                results=[],
            )
            decision = self.evidence_gate.evaluate(safe_retrieval)
            return self._abstained_response(
                safe_retrieval,
                decision,
                "Retrieved evidence was blocked by the personal-data policy.",
                security_reports=security_reports,
                safe_question=safe_question,
            )
        decision = self.evidence_gate.evaluate(retrieval)

        if not decision.can_generate_answer:
            return self._abstained_response(
                retrieval,
                decision,
                self._gate_abstention_reason(decision),
                security_reports=security_reports,
                safe_question=safe_question,
            )

        context = build_evidence_context(
            retrieval,
            max_passages=self.max_passages,
            max_characters=self.max_characters,
        )
        context = context.model_copy(update={"question": normalized_question})
        context_security = self.prompt_security_scanner.inspect_retrieved_context(context)
        security_reports.append(context_security)
        if context_security.blocked:
            return self._abstained_response(
                retrieval,
                decision,
                "Retrieved evidence contained instruction-like content and was withheld.",
                context=context,
                security_reports=security_reports,
                safe_question=safe_question,
            )
        if not context.passages:
            return self._abstained_response(
                retrieval,
                decision,
                "Retrieved results contained no usable evidence passages.",
                context=context,
                security_reports=security_reports,
                safe_question=safe_question,
            )

        question_result, question_decision = self._verify_question_evidence(context)
        if not question_decision.can_generate_answer:
            return self._abstained_response(
                retrieval,
                decision,
                self._question_evidence_abstention_reason(question_decision),
                context=context,
                question_evidence_verification=question_result,
                question_evidence_decision=question_decision,
                security_reports=security_reports,
                safe_question=safe_question,
            )

        provider_request = ChatCompletionRequest(
            messages=build_generation_messages(
                context,
                conversation_history=safe_history,
                current_question=normalized_question,
            ),
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
            response_schema=GENERATED_ANSWER_JSON_SCHEMA,
            response_schema_name="knowledgepilot_answer",
            strict_json_schema=True,
        )
        completion = self.provider.complete(provider_request)
        return self._finalize_completion(
            retrieval,
            decision,
            context,
            completion,
            question_evidence_verification=question_result,
            question_evidence_decision=question_decision,
            security_reports=security_reports,
            safe_question=safe_question,
        )

    def answer_stream(
        self,
        request: RetrievalRequest,
        *,
        conversation_history: Sequence[ConversationMessage] = (),
        current_question: str | None = None,
    ) -> Iterator[AnswerGenerationEvent]:
        """Stream safe status events, withholding answer content until verified."""

        question_source = request.query if current_question is None else current_question
        normalized_question = question_source.strip()
        if not normalized_question or len(normalized_question) > 2_000:
            raise ValueError(
                "The answer question must contain between 1 and 2000 characters"
            )
        safe_question: str | None = None
        safe_history: Sequence[ConversationMessage] = conversation_history
        pii_reports: list[PromptSecurityReport] = []
        if self.pii_policy_engine is not None:
            processed_question, pii_report, pii_blocked = self._apply_pii_text(
                normalized_question, surface="user_input"
            )
            if pii_report is not None:
                pii_reports.append(pii_report)
            if processed_question is not None and len(processed_question) > 2_000:
                pii_reports.append(
                    PromptSecurityReport(
                        surface="user_input",
                        blocked=True,
                        finding_codes=["pii_redaction_exceeds_query_limit"],
                    )
                )
                processed_question = None
                pii_blocked = True
            safe_question = processed_question or "[USER_INPUT_WITHHELD_BY_PII_POLICY]"
            if pii_blocked or processed_question is None:
                retrieval = RetrievalResponse(query=safe_question, result_count=0, results=[])
                decision = self.evidence_gate.evaluate(retrieval)
                response = self._abstained_response(
                    retrieval,
                    decision,
                    "The request was blocked by the personal-data policy.",
                    security_reports=pii_reports,
                    safe_question=safe_question,
                )
                yield AnswerGenerationEvent(
                    "security.check",
                    {"surface": "user_input", "blocked": True, "finding_codes": ["pii_detected_blocked"]},
                )
                yield AnswerGenerationEvent(
                    "answer.verified", {"status": response.answer.status}, response
                )
                return
            normalized_question = processed_question
            if request.query == question_source:
                request = request.model_copy(update={"query": processed_question})
            else:
                safe_query, query_report, query_blocked = self._apply_pii_text(
                    request.query, surface="user_input"
                )
                if query_report is not None:
                    pii_reports.append(query_report)
                if safe_query is not None and len(safe_query) > 2_000:
                    pii_reports.append(
                        PromptSecurityReport(
                            surface="user_input",
                            blocked=True,
                            finding_codes=["pii_redaction_exceeds_query_limit"],
                        )
                    )
                    safe_query = None
                    query_blocked = True
                if query_blocked or safe_query is None:
                    retrieval = RetrievalResponse(query=safe_question, result_count=0, results=[])
                    decision = self.evidence_gate.evaluate(retrieval)
                    response = self._abstained_response(
                        retrieval,
                        decision,
                        "The retrieval query was blocked by the personal-data policy.",
                        security_reports=pii_reports,
                        safe_question=safe_question,
                    )
                    yield AnswerGenerationEvent(
                        "security.check",
                        {"surface": "user_input", "blocked": True, "finding_codes": ["pii_detected_blocked"]},
                    )
                    yield AnswerGenerationEvent(
                        "answer.verified", {"status": response.answer.status}, response
                    )
                    return
                request = request.model_copy(update={"query": safe_query})
            safe_history_list, history_pii_reports, history_pii_blocked = (
                self._apply_pii_history(conversation_history)
            )
            pii_reports.extend(history_pii_reports)
            if history_pii_blocked:
                retrieval = RetrievalResponse(query=safe_question, result_count=0, results=[])
                decision = self.evidence_gate.evaluate(retrieval)
                response = self._abstained_response(
                    retrieval,
                    decision,
                    "Conversation history was blocked by the personal-data policy.",
                    security_reports=pii_reports,
                    safe_question=safe_question,
                )
                yield AnswerGenerationEvent(
                    "security.check",
                        {"surface": "user_input", "blocked": True, "finding_codes": ["pii_detected_blocked"]},
                )
                yield AnswerGenerationEvent(
                    "answer.verified", {"status": response.answer.status}, response
                )
                return
            safe_history = safe_history_list
        input_security = self.prompt_security_scanner.inspect_user_input(
            normalized_question
        )
        security_reports = [*pii_reports, input_security]
        for report in pii_reports:
            yield AnswerGenerationEvent(
                "security.check",
                {
                    "surface": report.surface,
                    "blocked": report.blocked,
                    "finding_codes": report.finding_codes,
                    "affected_evidence_ids": report.affected_evidence_ids,
                },
            )
        yield AnswerGenerationEvent(
            "security.check",
            {
                "surface": input_security.surface,
                "blocked": input_security.blocked,
                "finding_codes": input_security.finding_codes,
            },
        )
        if input_security.blocked:
            retrieval = RetrievalResponse(
                query=normalized_question,
                result_count=0,
                results=[],
            )
            decision = self.evidence_gate.evaluate(retrieval)
            response = self._abstained_response(
                retrieval,
                decision,
                "The request was blocked by the prompt-injection security policy.",
                security_reports=security_reports,
                safe_question=safe_question,
            )
            yield AnswerGenerationEvent(
                "answer.verified", {"status": response.answer.status}, response
            )
            return

        if safe_history:
            history_security = self.prompt_security_scanner.inspect_conversation_history(
                [message.content for message in safe_history]
            )
            security_reports.append(history_security)
            yield AnswerGenerationEvent(
                "security.check",
                {
                    "surface": history_security.surface,
                    "blocked": history_security.blocked,
                    "finding_codes": history_security.finding_codes,
                },
            )
            if history_security.blocked:
                retrieval = RetrievalResponse(
                    query=normalized_question,
                    result_count=0,
                    results=[],
                )
                decision = self.evidence_gate.evaluate(retrieval)
                response = self._abstained_response(
                    retrieval,
                    decision,
                    "Conversation history contained instruction-like content and was withheld.",
                    security_reports=security_reports,
                    safe_question=safe_question,
                )
                yield AnswerGenerationEvent(
                    "answer.verified", {"status": response.answer.status}, response
                )
                return

        yield AnswerGenerationEvent("retrieval.started")
        retrieval = self.retriever.retrieve(request)
        retrieval, retrieval_pii_reports, retrieval_pii_blocked = (
            self._apply_pii_retrieval(retrieval)
        )
        security_reports.extend(retrieval_pii_reports)
        for report in retrieval_pii_reports:
            yield AnswerGenerationEvent(
                "security.check",
                {
                    "surface": report.surface,
                    "blocked": report.blocked,
                    "finding_codes": report.finding_codes,
                    "affected_evidence_ids": report.affected_evidence_ids,
                },
            )
        if retrieval_pii_blocked or retrieval is None:
            safe_retrieval = RetrievalResponse(
                query=normalized_question,
                result_count=0,
                results=[],
            )
            decision = self.evidence_gate.evaluate(safe_retrieval)
            response = self._abstained_response(
                safe_retrieval,
                decision,
                "Retrieved evidence was blocked by the personal-data policy.",
                security_reports=security_reports,
                safe_question=safe_question,
            )
            yield AnswerGenerationEvent(
                "security.check",
                {"surface": "retrieved_context", "blocked": True, "finding_codes": ["pii_detected_blocked"]},
            )
            yield AnswerGenerationEvent(
                "answer.verified", {"status": response.answer.status}, response
            )
            return
        yield AnswerGenerationEvent(
            "retrieval.completed",
            {"candidate_count": len(retrieval.results)},
        )
        decision = self.evidence_gate.evaluate(retrieval)
        yield AnswerGenerationEvent(
            "evidence.gate",
            {
                "can_generate_answer": decision.can_generate_answer,
                "reason": decision.reason,
            },
        )

        if not decision.can_generate_answer:
            response = self._abstained_response(
                retrieval,
                decision,
                self._gate_abstention_reason(decision),
                security_reports=security_reports,
                safe_question=safe_question,
            )
            yield AnswerGenerationEvent(
                "answer.verified", {"status": response.answer.status}, response
            )
            return

        context = build_evidence_context(
            retrieval,
            max_passages=self.max_passages,
            max_characters=self.max_characters,
        )
        context = context.model_copy(update={"question": normalized_question})
        context_security = self.prompt_security_scanner.inspect_retrieved_context(context)
        security_reports.append(context_security)
        yield AnswerGenerationEvent(
            "security.check",
            {
                "surface": context_security.surface,
                "blocked": context_security.blocked,
                "finding_codes": context_security.finding_codes,
                "affected_evidence_ids": context_security.affected_evidence_ids,
            },
        )
        if context_security.blocked:
            response = self._abstained_response(
                retrieval,
                decision,
                "Retrieved evidence contained instruction-like content and was withheld.",
                context=context,
                security_reports=security_reports,
                safe_question=safe_question,
            )
            yield AnswerGenerationEvent(
                "answer.verified", {"status": response.answer.status}, response
            )
            return
        if not context.passages:
            response = self._abstained_response(
                retrieval,
                decision,
                "Retrieved results contained no usable evidence passages.",
                context=context,
                security_reports=security_reports,
                safe_question=safe_question,
            )
            yield AnswerGenerationEvent(
                "answer.verified", {"status": response.answer.status}, response
            )
            return

        question_result, question_decision = self._verify_question_evidence(context)
        yield AnswerGenerationEvent(
            "question.evidence",
            {
                "can_generate_answer": question_decision.can_generate_answer,
                "verdict": question_decision.verdict,
                "reason": question_decision.reason,
            },
        )
        if not question_decision.can_generate_answer:
            response = self._abstained_response(
                retrieval,
                decision,
                self._question_evidence_abstention_reason(question_decision),
                context=context,
                question_evidence_verification=question_result,
                question_evidence_decision=question_decision,
                security_reports=security_reports,
                safe_question=safe_question,
            )
            yield AnswerGenerationEvent(
                "answer.verified", {"status": response.answer.status}, response
            )
            return

        provider_request = ChatCompletionRequest(
            messages=build_generation_messages(
                context,
                conversation_history=safe_history,
                current_question=normalized_question,
            ),
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
            response_schema=GENERATED_ANSWER_JSON_SCHEMA,
            response_schema_name="knowledgepilot_answer",
            strict_json_schema=True,
        )
        yield AnswerGenerationEvent("generation.started")

        chunks = self.provider.stream(provider_request)
        content_parts: list[str] = []
        received_characters = 0
        # Emit one progress signal as soon as any delta arrives, even when a
        # short structured response never reaches the regular 128-char step.
        next_progress_threshold = 1
        model: str | None = None
        provider: str | None = None
        finish_reason: str | None = None
        try:
            for chunk in chunks:
                if chunk.model:
                    model = chunk.model
                if chunk.provider:
                    provider = chunk.provider
                if chunk.finish_reason:
                    finish_reason = chunk.finish_reason
                if chunk.content:
                    if received_characters + len(chunk.content) > MAX_STREAM_RESPONSE_CHARACTERS:
                        raise RuntimeError(
                            "Chat provider stream exceeded the configured response limit"
                        )
                    content_parts.append(chunk.content)
                    received_characters += len(chunk.content)
                    if received_characters >= next_progress_threshold:
                        yield AnswerGenerationEvent(
                            "generation.progress",
                            {"received_characters": received_characters},
                        )
                        next_progress_threshold = received_characters + 128
        finally:
            close_stream = getattr(chunks, "close", None)
            if callable(close_stream):
                close_stream()

        if not content_parts or not finish_reason:
            raise RuntimeError("Chat provider returned an incomplete stream")
        if model is None:
            model = getattr(self.provider, "model", None)
        if not model:
            raise RuntimeError("Chat provider stream omitted its model identifier")

        completion = ChatCompletionResponse(
            content="".join(content_parts),
            model=model,
            finish_reason=finish_reason,
            provider=provider or type(self.provider).__name__,
        )
        response = self._finalize_completion(
            retrieval,
            decision,
            context,
            completion,
            question_evidence_verification=question_result,
            question_evidence_decision=question_decision,
            security_reports=security_reports,
            safe_question=safe_question,
        )
        for report in response.security_reports:
            if report.surface == "generated_output" and report.finding_codes:
                yield AnswerGenerationEvent(
                    "security.check",
                    {
                        "surface": report.surface,
                        "blocked": report.blocked,
                        "finding_codes": report.finding_codes,
                    },
                )
        yield AnswerGenerationEvent(
            "answer.verified", {"status": response.answer.status}, response
        )

    def _finalize_completion(
        self,
        retrieval: RetrievalResponse,
        decision: EvidenceGateDecision,
        context: EvidenceContext,
        completion: ChatCompletionResponse,
        *,
        question_evidence_verification: QuestionEvidenceSufficiencyResult | None = None,
        question_evidence_decision: QuestionEvidenceSufficiencyDecision | None = None,
        security_reports: Sequence[PromptSecurityReport] = (),
        safe_question: str | None = None,
    ) -> AnswerGenerationResponse:
        """Parse and validate one complete provider response before returning it."""

        generated_answer = parse_generated_answer(completion)
        pii_reports: list[PromptSecurityReport] = []
        generated_answer, pii_reports, pii_blocked = self._apply_pii_answer(
            generated_answer
        )
        if pii_blocked or generated_answer is None:
            withheld = GeneratedAnswer(
                status="abstained",
                claims=[],
                abstention_reason=(
                    "The generated response was withheld by the personal-data policy."
                ),
            )
            return AnswerGenerationResponse(
                retrieval=retrieval,
                evidence_decision=decision,
                answer=withheld,
                evidence_context=context,
                question_evidence_verification=question_evidence_verification,
                question_evidence_decision=question_evidence_decision,
                security_reports=[*security_reports, *pii_reports],
                safe_question=safe_question,
                provider=completion.provider,
                model=completion.model,
            )
        completed_security_reports = [*security_reports, *pii_reports]
        citation_report = validate_answer_citations(generated_answer, context)
        output_security = self.prompt_security_scanner.inspect_generated_output(
            generated_answer
        )
        completed_security_reports.append(output_security)

        if output_security.blocked:
            withheld = GeneratedAnswer(
                status="abstained",
                claims=[],
                abstention_reason=(
                    "The generated response matched a sensitive-data disclosure "
                    "rule and was withheld."
                ),
            )
            return AnswerGenerationResponse(
                retrieval=retrieval,
                evidence_decision=decision,
                answer=withheld,
                evidence_context=context,
                citation_validation=citation_report,
                question_evidence_verification=question_evidence_verification,
                question_evidence_decision=question_evidence_decision,
                security_reports=completed_security_reports,
                safe_question=safe_question,
                provider=completion.provider,
                model=completion.model,
            )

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
                question_evidence_verification=question_evidence_verification,
                question_evidence_decision=question_evidence_decision,
                security_reports=completed_security_reports,
                safe_question=safe_question,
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
                question_evidence_verification=question_evidence_verification,
                question_evidence_decision=question_evidence_decision,
                security_reports=completed_security_reports,
                safe_question=safe_question,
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
                question_evidence_verification=question_evidence_verification,
                question_evidence_decision=question_evidence_decision,
                security_reports=completed_security_reports,
                safe_question=safe_question,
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
            question_evidence_verification=question_evidence_verification,
            question_evidence_decision=question_evidence_decision,
            security_reports=completed_security_reports,
            safe_question=safe_question,
            provider=completion.provider,
            model=completion.model,
        )

    def _verify_question_evidence(
        self, context: EvidenceContext
    ) -> tuple[
        QuestionEvidenceSufficiencyResult | None,
        QuestionEvidenceSufficiencyDecision,
    ]:
        """Run the pre-generation check and convert every failure into abstention."""

        if self.question_evidence_verifier is None:
            return None, QuestionEvidenceSufficiencyDecision(
                valid=False,
                can_generate_answer=False,
                reason="verifier_not_configured",
                errors=["Question-level evidence verification is not configured."],
            )

        try:
            result = self.question_evidence_verifier.verify(context.question, context)
            if not isinstance(result, QuestionEvidenceSufficiencyResult):
                raise TypeError("Question verifier returned an unsupported result type")
            decision = validate_question_evidence_sufficiency(context, result)
        except Exception:  # noqa: BLE001 - any verifier failure must fail closed
            return None, QuestionEvidenceSufficiencyDecision(
                valid=False,
                can_generate_answer=False,
                reason="verifier_failed",
                errors=["Question-level evidence verification failed."],
            )
        return result, decision

    @staticmethod
    def _question_evidence_abstention_reason(
        decision: QuestionEvidenceSufficiencyDecision,
    ) -> str:
        reasons = {
            "verifier_not_configured": (
                "Question-level evidence verification is not configured. "
                "Answer generation was blocked."
            ),
            "verifier_failed": (
                "Question-level evidence verification failed. "
                "Answer generation was blocked."
            ),
            "invalid_evidence_reference": (
                "The question verifier referenced evidence outside the supplied "
                "context. Answer generation was blocked."
            ),
            "insufficient_evidence": (
                "insufficient evidence: the retrieved passages do not support "
                "the complete question. "
                "Answer generation was blocked."
            ),
            "conflicting_evidence": (
                "conflicting evidence: the retrieved passages contain materially "
                "incompatible information. "
                "Answer generation was blocked."
            ),
            "ambiguous_question_or_evidence": (
                "ambiguous question or evidence: the question or passages admit "
                "multiple material interpretations. "
                "Answer generation was blocked."
            ),
        }
        return reasons.get(
            decision.reason,
            "Question-level evidence sufficiency was not established. "
            "Answer generation was blocked.",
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
        question_evidence_verification: QuestionEvidenceSufficiencyResult | None = None,
        question_evidence_decision: QuestionEvidenceSufficiencyDecision | None = None,
        security_reports: Sequence[PromptSecurityReport] = (),
        safe_question: str | None = None,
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
            question_evidence_verification=question_evidence_verification,
            question_evidence_decision=question_evidence_decision,
            security_reports=list(security_reports),
            safe_question=safe_question,
        )
