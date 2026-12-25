"""End-to-end unit coverage for optional PII policy enforcement in answers."""

from __future__ import annotations

import json

from backend.generation.providers.base import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from backend.generation.question_evidence import QuestionEvidenceSufficiencyResult
from backend.generation.schema import GeneratedAnswer
from backend.generation.semantic_verification import (
    ClaimEvidenceCheck,
    SemanticVerificationResult,
)
from backend.generation.service import AnswerGenerationService
from backend.retrieval.evidence_gate import EvidenceSufficiencyGate
from backend.retrieval.schema import RetrievalHit, RetrievalRequest, RetrievalResponse
from backend.security.pii_dlp import (
    PiiDetectionReport,
    PiiFinding,
    PiiRedactionResult,
)
from backend.security.pii_policy import PiiPolicyConfig, PiiPolicyEngine

EMAIL = "contact@example.com"


class FakePiiProvider:
    def analyze(self, text: str, *, surface="standalone"):
        start = text.find(EMAIL)
        findings = (
            [
                PiiFinding(
                    entity_type="EMAIL_ADDRESS",
                    start=start,
                    end=start + len(EMAIL),
                    score=0.99,
                )
            ]
            if start >= 0
            else []
        )
        return PiiDetectionReport(
            surface=surface,
            entity_count=len(findings),
            entity_types=["EMAIL_ADDRESS"] if findings else [],
            findings=findings,
        )

    def redact(self, text: str, *, surface="standalone"):
        report = self.analyze(text, surface=surface)
        redacted_text = text.replace(EMAIL, "[EMAIL_ADDRESS]")
        return PiiRedactionResult(
            redacted_text=redacted_text,
            detection=report,
            redacted=report.entity_count > 0,
        )


class FakeRetriever:
    def __init__(self) -> None:
        text = f"The token TTL is 60 minutes. Contact {EMAIL} for support."
        self.response = RetrievalResponse(
            query="What is the token TTL?",
            result_count=1,
            results=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk-1",
                    document_id="doc-1",
                    filename="auth-manual.pdf",
                    file_type="pdf",
                    text=text,
                    page_number=3,
                    chunk_index=0,
                    score=0.95,
                    score_type="cosine",
                    citation="auth-manual.pdf, p. 3",
                    start_char=0,
                    end_char=len(text),
                )
            ],
        )
        self.requests: list[RetrievalRequest] = []

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.requests.append(request)
        return self.response


class FakeProvider:
    model = "fake-model"

    def __init__(self) -> None:
        self.requests: list[ChatCompletionRequest] = []
        self.content = json.dumps(
            {
                "status": "answered",
                "claims": [
                    {
                        "text": f"The TTL is 60 minutes. Contact {EMAIL}.",
                        "evidence_ids": ["chunk-1"],
                    }
                ],
                "abstention_reason": None,
            }
        )

    def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.requests.append(request)
        return ChatCompletionResponse(
            content=self.content,
            model=self.model,
            finish_reason="stop",
            provider="fake",
        )

    def stream(self, request: ChatCompletionRequest):
        self.requests.append(request)
        yield ChatCompletionChunk(
            content=self.content,
            model=self.model,
            provider="fake",
            finish_reason="stop",
        )


class FakeQuestionEvidenceVerifier:
    def verify(self, question, context):
        return QuestionEvidenceSufficiencyResult(
            verdict="sufficient",
            supporting_evidence_ids=[passage.evidence_id for passage in context.passages],
            rationale="The supplied passage supports the question.",
        )


class FakeClaimVerifier:
    def verify(self, answer: GeneratedAnswer, context):
        return SemanticVerificationResult(
            checks=[
                ClaimEvidenceCheck(
                    claim_index=index,
                    verdict="supported",
                    supporting_evidence_ids=claim.evidence_ids,
                    rationale="The claim is supported by the test evidence.",
                )
                for index, claim in enumerate(answer.claims, start=1)
            ]
        )


def make_service(*, stream: bool = False):
    retriever = FakeRetriever()
    provider = FakeProvider()
    policy = PiiPolicyEngine(
        FakePiiProvider(),
        PiiPolicyConfig(
            default_action="allow",
            surface_actions={
                "retrieved_context": "redact",
                "generated_output": "redact",
            },
        ),
    )
    service = AnswerGenerationService(
        retriever,
        provider,
        claim_verifier=FakeClaimVerifier(),
        question_evidence_verifier=FakeQuestionEvidenceVerifier(),
        evidence_gate=EvidenceSufficiencyGate({"cosine": 0.8}),
        pii_policy_engine=policy,
    )
    request = RetrievalRequest(
        query="What is the token TTL?",
        top_k=5,
        document_ids=["doc-1"],
    )
    return service, retriever, provider, request


def test_pii_block_on_user_input_prevents_retrieval_and_generation() -> None:
    retriever = FakeRetriever()
    provider = FakeProvider()
    policy = PiiPolicyEngine(FakePiiProvider())
    service = AnswerGenerationService(
        retriever,
        provider,
        question_evidence_verifier=FakeQuestionEvidenceVerifier(),
        evidence_gate=EvidenceSufficiencyGate({"cosine": 0.8}),
        pii_policy_engine=policy,
    )
    request = RetrievalRequest(query=f"What is the TTL for {EMAIL}?", top_k=5)

    response = service.answer(request)

    assert response.answer.status == "abstained"
    assert response.safe_question == "[USER_INPUT_WITHHELD_BY_PII_POLICY]"
    assert retriever.requests == []
    assert provider.requests == []
    assert EMAIL not in str(response.security_reports)


def test_user_input_alert_emits_only_pii_category_metadata() -> None:
    service, _retriever, _provider, request = make_service()
    service.pii_policy_engine = PiiPolicyEngine(
        FakePiiProvider(),
        PiiPolicyConfig(
            default_action="allow",
            surface_actions={"user_input": "alert"},
        ),
    )

    response = service.answer(
        request,
        current_question=f"What is the token TTL? Contact {EMAIL}",
    )

    alert_reports = [
        report
        for report in response.security_reports
        if report.surface == "user_input" and report.pii_alert
    ]
    assert len(alert_reports) == 1
    assert alert_reports[0].pii_entity_count == 1
    assert alert_reports[0].pii_entity_types == ["EMAIL_ADDRESS"]
    assert EMAIL not in str(alert_reports)


def test_redacted_user_question_is_also_used_as_retrieval_query() -> None:
    retriever = FakeRetriever()
    provider = FakeProvider()
    policy = PiiPolicyEngine(
        FakePiiProvider(),
        PiiPolicyConfig(
            default_action="allow",
            surface_actions={"user_input": "redact"},
        ),
    )
    service = AnswerGenerationService(
        retriever,
        provider,
        claim_verifier=FakeClaimVerifier(),
        question_evidence_verifier=FakeQuestionEvidenceVerifier(),
        evidence_gate=EvidenceSufficiencyGate({"cosine": 0.8}),
        pii_policy_engine=policy,
    )
    request = RetrievalRequest(
        query=f"What is the token TTL? Contact {EMAIL}",
        top_k=5,
        document_ids=["doc-1"],
    )

    response = service.answer(request)

    assert response.safe_question is not None
    assert EMAIL not in response.safe_question
    assert "[EMAIL_ADDRESS]" in response.safe_question
    assert len(retriever.requests) == 1
    assert EMAIL not in retriever.requests[0].query
    assert "[EMAIL_ADDRESS]" in retriever.requests[0].query


def test_sync_generation_redacts_retrieved_and_generated_pii() -> None:
    service, _retriever, provider, request = make_service()

    response = service.answer(request)

    assert response.answer.status == "answered"
    assert EMAIL not in response.evidence_context.model_dump_json()
    assert EMAIL not in response.retrieval.model_dump_json()
    assert EMAIL not in response.answer.model_dump_json()
    assert "[EMAIL_ADDRESS]" in response.answer.claims[0].text
    assert EMAIL not in provider.requests[0].messages[0].content


def test_retrieval_redaction_covers_hits_outside_bounded_generation_context() -> None:
    service, retriever, _provider, request = make_service()
    service.max_passages = 1
    second_text = f"Escalation contact: {EMAIL}"
    second_hit = retriever.response.results[0].model_copy(
        update={
            "rank": 2,
            "chunk_id": "chunk-2",
            "text": second_text,
            "citation": "support-guide.pdf, p. 4",
            "page_number": 4,
            "score": 0.9,
        }
    )
    retriever.response = retriever.response.model_copy(
        update={
            "result_count": 2,
            "results":[*retriever.response.results, second_hit],
        }
    )

    response = service.answer(request)

    assert len(response.evidence_context.passages) == 1
    assert len(response.retrieval.results) == 2
    assert EMAIL not in response.retrieval.results[1].text
    assert "[EMAIL_ADDRESS]" in response.retrieval.results[1].text


def test_streaming_generation_applies_the_same_pii_policy() -> None:
    service, _retriever, provider, request = make_service(stream=True)

    events = list(service.answer_stream(request))
    completed = next(event.response for event in events if event.response is not None)

    assert completed is not None
    assert completed.answer.status == "answered"
    assert EMAIL not in completed.evidence_context.model_dump_json()
    assert EMAIL not in completed.retrieval.model_dump_json()
    assert EMAIL not in completed.answer.model_dump_json()
    assert "[EMAIL_ADDRESS]" in completed.answer.claims[0].text
    assert EMAIL not in provider.requests[0].messages[0].content
