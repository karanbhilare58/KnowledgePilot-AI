import asyncio
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from backend.api import (
    AuthenticatedPrincipal,
    AuthenticationError,
    ConversationTurnRequest,
    TenantOwnerDocumentPolicy,
    apply_principal_scope,
    create_app,
)
from backend.api.app import _conversation_turn_request_hash
from backend.api.audit import PiiSecurityAuditEvent, SQLiteUploadAuditStore
from backend.conversations import SQLiteConversationStore
from backend.generation.schema import (
    AnswerClaim,
    CitationValidationReport,
    EvidenceContext,
    EvidencePassage,
    GeneratedAnswer,
)
from backend.generation.semantic_verification import (
    ClaimEvidenceCheck,
    SemanticVerificationDecision,
    SemanticVerificationResult,
)
from backend.generation.service import AnswerGenerationEvent, AnswerGenerationResponse
from backend.ingestion.schema import Document
from backend.retrieval.evidence_gate import EvidenceGateDecision
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse
from backend.security.prompt_injection import PromptSecurityReport


class StaticTokenVerifier:
    def verify(self, token: str) -> AuthenticatedPrincipal:
        if token == "owner-token":
            return AuthenticatedPrincipal(
                subject="owner-1",
                tenant_id="tenant-a",
                scopes=frozenset(
                    {
                        "documents:read",
                        "conversations:read",
                        "conversations:write",
                        "conversations:delete",
                    }
                ),
            )
        if token == "tenant-reader-token":
            return AuthenticatedPrincipal(
                subject="reviewer-1",
                tenant_id="tenant-a",
                scopes=frozenset({"documents:read", "documents:read:any"}),
            )
        if token == "no-scope-token":
            return AuthenticatedPrincipal(
                subject="user-2",
                tenant_id="tenant-a",
                scopes=frozenset(),
            )
        if token == "other-owner-token":
            return AuthenticatedPrincipal(
                subject="owner-2",
                tenant_id="tenant-a",
                scopes=frozenset(
                    {
                        "documents:read",
                        "conversations:read",
                        "conversations:write",
                        "conversations:delete",
                    }
                ),
            )
        if token == "other-tenant-token":
            return AuthenticatedPrincipal(
                subject="owner-1",
                tenant_id="tenant-b",
                scopes=frozenset(
                    {
                        "documents:read",
                        "conversations:read",
                        "conversations:write",
                        "conversations:delete",
                    }
                ),
            )
        if token == "conversation-read-only-token":
            return AuthenticatedPrincipal(
                subject="reader-1",
                tenant_id="tenant-a",
                scopes=frozenset({"conversations:read"}),
            )
        if token == "conversation-no-documents-token":
            return AuthenticatedPrincipal(
                subject="reader-2",
                tenant_id="tenant-a",
                scopes=frozenset({"conversations:read", "conversations:write"}),
            )
        if token == "security-audit-token":
            return AuthenticatedPrincipal(
                subject="security-operator-1",
                tenant_id="tenant-a",
                scopes=frozenset({"security:audit:read"}),
            )
        raise AuthenticationError("invalid token")


class RecordingRetriever:
    def __init__(self):
        self.requests: list[RetrievalRequest] = []

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.requests.append(request)
        return RetrievalResponse(query=request.query, result_count=0, results=[])


class RecordingAnswerService:
    def __init__(self, *, error: Exception | None = None, abstain: bool = False):
        self.error = error
        self.abstain = abstain
        self.calls: list[tuple[RetrievalRequest, list, str]] = []

    def answer(
        self,
        request: RetrievalRequest,
        *,
        conversation_history: list,
        current_question: str,
    ) -> AnswerGenerationResponse:
        self.calls.append((request, list(conversation_history), current_question))
        if self.error is not None:
            raise self.error

        retrieval = RetrievalResponse(query=request.query, result_count=0, results=[])
        gate = EvidenceGateDecision(
            status="uncalibrated" if self.abstain else "sufficient",
            can_generate_answer=not self.abstain,
            reason="score_type_not_calibrated" if self.abstain else "meets_minimum_score",
            score_type=None if self.abstain else "cosine",
            top_score=None if self.abstain else 0.95,
            minimum_score=None if self.abstain else 0.8,
        )
        if self.abstain:
            return AnswerGenerationResponse(
                retrieval=retrieval,
                evidence_decision=gate,
                answer=GeneratedAnswer(
                    status="abstained",
                    abstention_reason="The evidence gate is not calibrated.",
                ),
            )

        context = EvidenceContext(
            question=current_question,
            passages=[
                EvidencePassage(
                    evidence_id="chunk-1",
                    rank=1,
                    filename="redis-guide.md",
                    citation="redis-guide.md",
                    page_number=None,
                    text="Redis eviction removes keys when the configured policy requires it.",
                )
            ],
            included_characters=len(
                "Redis eviction removes keys when the configured policy requires it."
            ),
            excluded_passages=0,
        )
        answer = GeneratedAnswer(
            status="answered",
            claims=[
                AnswerClaim(
                    text="Redis eviction removes keys according to the configured policy.",
                    evidence_ids=["chunk-1"],
                )
            ],
        )
        verification = SemanticVerificationResult(
            checks=[
                ClaimEvidenceCheck(
                    claim_index=1,
                    verdict="supported",
                    supporting_evidence_ids=["chunk-1"],
                    rationale="The passage directly supports the claim.",
                )
            ]
        )
        return AnswerGenerationResponse(
            retrieval=retrieval,
            evidence_decision=gate,
            answer=answer,
            evidence_context=context,
            citation_validation=CitationValidationReport(
                valid=True,
                cited_evidence_ids=["chunk-1"],
            ),
            semantic_verification=verification,
            semantic_decision=SemanticVerificationDecision(
                valid=True,
                verified_claim_count=1,
                supported_claim_count=1,
                contradicted_claim_count=0,
                insufficient_claim_count=0,
            ),
            provider="fake",
            model="fake-model",
        )


class PiiAlertAnswerService(RecordingAnswerService):
    def answer(
        self,
        request: RetrievalRequest,
        *,
        conversation_history: list,
        current_question: str,
    ) -> AnswerGenerationResponse:
        response = super().answer(
            request,
            conversation_history=conversation_history,
            current_question=current_question,
        )
        return response.model_copy(
            update={
                "security_reports": [
                    PromptSecurityReport(
                        surface="user_input",
                        blocked=False,
                        finding_codes=["pii_detected_alert"],
                        pii_alert=True,
                        pii_entity_count=1,
                        pii_entity_types=["EMAIL_ADDRESS"],
                    )
                ]
            }
        )


@pytest.fixture
def api_setup():
    retriever = RecordingRetriever()
    app = create_app(
        retriever,
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
    )
    return TestClient(app), retriever


def test_health_route_is_public_and_contains_no_identity_data(api_setup):
    client, _ = api_setup

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_pii_audit_delivery_status_requires_dedicated_scope(tmp_path):
    audit_store = SQLiteUploadAuditStore(tmp_path / "audit.sqlite3")
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        upload_audit_store=audit_store,
    )

    with TestClient(app) as client:
        anonymous = client.get("/v1/admin/security-audit/delivery")
        regular_user = client.get(
            "/v1/admin/security-audit/delivery",
            headers={"Authorization": "Bearer owner-token"},
        )
        operator = client.get(
            "/v1/admin/security-audit/delivery",
            headers={"Authorization": "Bearer security-audit-token"},
        )

    assert anonymous.status_code == 401
    assert regular_user.status_code == 403
    assert operator.status_code == 200
    assert operator.json() == {
        "forwarding_configured": False,
        "total": 0,
        "delivered": 0,
        "dead_lettered": 0,
        "pending": 0,
        "leased": 0,
        "oldest_pending_age_seconds": 0,
        "oldest_dead_letter_age_seconds": 0,
        "seconds_since_last_successful_delivery": None,
        "retry_ready": 0,
        "expired_leases": 0,
    }
    audit_store.close()


def test_pii_audit_delivery_status_returns_aggregate_counts_only(tmp_path):
    audit_store = SQLiteUploadAuditStore(tmp_path / "audit.sqlite3")
    audit_store.append_pii_alert(
        PiiSecurityAuditEvent(
            request_id="request-1",
            tenant_id="tenant-private",
            owner_id="owner-private",
            surface="user_input",
            resource_type="conversation_turn",
            resource_id="conversation-1",
            alert_count=1,
            entity_count=1,
            entity_types=["EMAIL_ADDRESS"],
        )
    )
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        upload_audit_store=audit_store,
        pii_audit_forwarding_enabled=True,
    )

    with TestClient(app) as client:
        response = client.get(
            "/v1/admin/security-audit/delivery",
            headers={"Authorization": "Bearer security-audit-token"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["forwarding_configured"] is True
    assert payload["total"] == 1
    assert payload["delivered"] == 0
    assert payload["dead_lettered"] == 0
    assert payload["pending"] == 1
    assert payload["leased"] == 0
    assert payload["oldest_pending_age_seconds"] >= 0
    assert payload["oldest_dead_letter_age_seconds"] == 0
    assert payload["seconds_since_last_successful_delivery"] is None
    assert payload["retry_ready"] == 1
    assert payload["expired_leases"] == 0
    assert "tenant-private" not in response.text
    assert "owner-private" not in response.text
    audit_store.close()


def test_pii_audit_delivery_status_returns_503_without_audit_store():
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
    )

    with TestClient(app) as client:
        response = client.get(
            "/v1/admin/security-audit/delivery",
            headers={"Authorization": "Bearer security-audit-token"},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == "PII audit delivery status is unavailable"


def test_prometheus_security_audit_metrics_require_scope_and_hide_event_details(
    tmp_path,
):
    audit_store = SQLiteUploadAuditStore(tmp_path / "audit.sqlite3")
    audit_store.append_pii_alert(
        PiiSecurityAuditEvent(
            request_id="private-request",
            tenant_id="private-tenant",
            owner_id="private-owner",
            surface="user_input",
            resource_type="conversation_turn",
            resource_id="private-conversation",
            alert_count=1,
            entity_count=1,
            entity_types=["EMAIL_ADDRESS"],
        )
    )
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        upload_audit_store=audit_store,
        pii_audit_forwarding_enabled=True,
    )

    with TestClient(app) as client:
        forbidden = client.get(
            "/metrics/security-audit",
            headers={"Authorization": "Bearer owner-token"},
        )
        response = client.get(
            "/metrics/security-audit",
            headers={"Authorization": "Bearer security-audit-token"},
        )

    assert forbidden.status_code == 403
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert "knowledgepilot_pii_audit_forwarding_configured 1" in response.text
    assert 'knowledgepilot_pii_audit_outbox_events{state="pending"} 1' in response.text
    assert "knowledgepilot_pii_audit_retry_ready_events 1" in response.text
    assert (
        "knowledgepilot_pii_audit_seconds_since_last_successful_delivery -1"
        in response.text
    )
    assert "private-request" not in response.text
    assert "private-tenant" not in response.text
    assert "private-owner" not in response.text
    assert "private-conversation" not in response.text
    audit_store.close()


def test_api_responses_include_security_and_no_store_headers(api_setup):
    client, _ = api_setup

    health = client.get("/health")
    unauthorized = client.post("/v1/search", json={"query": "Qdrant"})

    for response in (health, unauthorized):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert (
            response.headers["permissions-policy"]
            == "camera=(), microphone=(), geolocation=()"
        )
        assert response.headers["cache-control"] == "no-store"

    assert unauthorized.status_code == 401


def test_openapi_marks_search_as_bearer_authenticated(api_setup):
    client, _ = api_setup

    schema = client.get("/openapi.json").json()

    assert schema["paths"]["/v1/search"]["post"]["security"] == [
        {"HTTPBearer": []}
    ]
    assert "tenant_id" not in schema["components"]["schemas"]["SearchRequest"]["properties"]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer invalid-token"},
    ],
)
def test_search_rejects_missing_or_invalid_bearer_credentials(api_setup, headers):
    client, retriever = api_setup

    response = client.post("/v1/search", json={"query": "Qdrant"}, headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert retriever.requests == []


def test_search_rejects_authenticated_principal_without_required_scope(api_setup):
    client, retriever = api_setup

    response = client.post(
        "/v1/search",
        json={"query": "Qdrant"},
        headers={"Authorization": "Bearer no-scope-token"},
    )

    assert response.status_code == 403
    assert retriever.requests == []


@pytest.mark.parametrize(
    "forged_fields",
    [
        {"tenant_id": "tenant-b"},
        {"owner_id": "victim"},
        {"document_ids": ["another-tenant-document"]},
    ],
)
def test_client_cannot_supply_tenant_owner_or_document_allow_lists(
    api_setup, forged_fields
):
    client, retriever = api_setup
    body = {"query": "Qdrant", **forged_fields}

    response = client.post(
        "/v1/search",
        json=body,
        headers={"Authorization": "Bearer owner-token"},
    )

    assert response.status_code == 422
    assert retriever.requests == []


def test_owner_search_uses_only_identity_derived_tenant_and_owner_filters(api_setup):
    client, retriever = api_setup

    response = client.post(
        "/v1/search",
        json={"query": "Qdrant", "top_k": 7, "file_types": [".PDF"]},
        headers={"Authorization": "Bearer owner-token"},
    )

    assert response.status_code == 200
    request = retriever.requests[0]
    assert request.tenant_id == "tenant-a"
    assert request.owner_id == "owner-1"
    assert request.document_ids is None
    assert request.top_k == 7
    assert request.file_types == ["pdf"]


def test_search_rejects_query_over_embedding_token_limit_before_retrieval():
    class TokenAwareRetriever(RecordingRetriever):
        max_query_tokens = 3

        @staticmethod
        def count_query_tokens(query: str) -> int:
            return len(query.split())

    retriever = TokenAwareRetriever()
    app = create_app(
        retriever,
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/search",
            json={"query": "this query has four words"},
            headers=auth(),
        )

    assert response.status_code == 422
    assert "exceeding the model limit" in response.json()["detail"]
    assert retriever.requests == []


def test_tenant_reader_can_read_other_owners_but_not_other_tenants(api_setup):
    client, retriever = api_setup

    response = client.post(
        "/v1/search",
        json={"query": "Qdrant"},
        headers={"Authorization": "Bearer tenant-reader-token"},
    )

    assert response.status_code == 200
    request = retriever.requests[0]
    assert request.tenant_id == "tenant-a"
    assert request.owner_id is None


def test_ingestion_scope_overwrites_untrusted_document_metadata():
    principal = AuthenticatedPrincipal(
        subject="trusted-user",
        tenant_id="trusted-tenant",
        scopes=frozenset({"documents:write"}),
    )
    document = Document(
        filename="upload.txt",
        file_type="txt",
        content="untrusted file content",
        tenant_id="attacker-tenant",
        owner_id="victim-user",
        metadata={"tenant_id": "metadata-tenant", "owner_id": "metadata-owner"},
    )

    scoped_document = apply_principal_scope(document, principal)

    assert scoped_document.tenant_id == "trusted-tenant"
    assert scoped_document.owner_id == "trusted-user"
    assert scoped_document.metadata == document.metadata
    assert document.tenant_id == "attacker-tenant"


@pytest.fixture
def conversation_api(tmp_path):
    store = SQLiteConversationStore(tmp_path / "api-conversations.sqlite3")
    answerer = RecordingAnswerService()
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        yield client, store, answerer
    store.close()


def test_chat_turn_returns_conflict_while_matching_request_is_in_flight(
    conversation_api,
):
    client, store, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]
    body = ConversationTurnRequest(question="What is Redis eviction?")
    key = "turn-request-in-flight"
    request_hash = _conversation_turn_request_hash(body)
    reservation = store.reserve_idempotent_turn(
        "tenant-a",
        "owner-1",
        conversation_id,
        key,
        request_hash,
    )

    response = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": body.question},
        headers={**auth(), "Idempotency-Key": key},
    )
    detail = store.get_conversation("tenant-a", "owner-1", conversation_id)
    store.release_idempotent_turn(
        "tenant-a", "owner-1", conversation_id, key, reservation.claim_token
    )

    assert response.status_code == 409
    assert "already in progress" in response.json()["detail"]
    assert answerer.calls == []
    assert detail.messages == []
    store.close()


@pytest.mark.parametrize("endpoint", ["turns", "turns/stream"])
def test_conversation_turn_drops_old_history_to_fit_embedding_token_budget(
    tmp_path, endpoint
):
    class TokenAwareRetriever(RecordingRetriever):
        max_query_tokens = 14

        @staticmethod
        def count_query_tokens(query: str) -> int:
            return len(query.split())

    retriever = TokenAwareRetriever()
    store = SQLiteConversationStore(tmp_path / "query-token-trim.sqlite3")
    answerer = RecordingAnswerService()
    app = create_app(
        retriever,
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )

    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        conversation_id = created["conversation_id"]
        store.append_message(
            "tenant-a", "owner-1", conversation_id, "user", "legacy topic"
        )
        store.append_message(
            "tenant-a", "owner-1", conversation_id, "assistant", "latest detail"
        )
        response = client.post(
            f"/v1/conversations/{conversation_id}/{endpoint}",
            json={"question": "what changed?"},
            headers=auth(),
        )

    expected_status = 201 if endpoint == "turns" else 200
    assert response.status_code == expected_status
    retrieval_query = answerer.calls[0][0].query
    assert "latest detail" in retrieval_query
    assert "legacy topic" not in retrieval_query
    assert retrieval_query.endswith("Current question: what changed?")
    assert len(retrieval_query.split()) <= 14
    store.close()


def auth(token="owner-token"):
    return {"Authorization": f"Bearer {token}"}


def test_conversation_create_append_and_read_lifecycle(conversation_api):
    client, _, _ = conversation_api

    created = client.post(
        "/v1/conversations",
        json={"title": "RAG design"},
        headers=auth(),
    )
    assert created.status_code == 201
    conversation_id = created.json()["conversation_id"]
    assert created.json()["message_count"] == 0

    appended = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "Explain hybrid retrieval"},
        headers=auth(),
    )
    assert appended.status_code == 201
    assert appended.json()["user_message"]["role"] == "user"
    assert appended.json()["assistant_message"]["role"] == "assistant"
    assert appended.json()["user_message"]["sequence"] == 1
    assert appended.json()["assistant_message"]["sequence"] == 2

    detail = client.get(
        f"/v1/conversations/{conversation_id}", headers=auth()
    )
    assert detail.status_code == 200
    assert detail.json()["conversation"]["message_count"] == 2
    assert detail.json()["messages"][0]["content"] == "Explain hybrid retrieval"
    assert detail.json()["messages"][0]["role"] == "user"
    assert detail.json()["messages"][1]["role"] == "assistant"
    assert detail.json()["history_truncated"] is False


def test_conversation_list_is_scoped_to_verified_subject_and_tenant(conversation_api):
    client, _, _ = conversation_api
    owner_conversation = client.post(
        "/v1/conversations", json={"title": "Owner one"}, headers=auth()
    ).json()
    client.post(
        "/v1/conversations",
        json={"title": "Owner two"},
        headers=auth("other-owner-token"),
    )
    client.post(
        "/v1/conversations",
        json={"title": "Tenant B"},
        headers=auth("other-tenant-token"),
    )

    owner_list = client.get("/v1/conversations", headers=auth())
    other_owner_list = client.get(
        "/v1/conversations", headers=auth("other-owner-token")
    )
    tenant_list = client.get(
        "/v1/conversations", headers=auth("other-tenant-token")
    )

    assert [item["title"] for item in owner_list.json()] == ["Owner one"]
    assert [item["title"] for item in other_owner_list.json()] == ["Owner two"]
    assert [item["title"] for item in tenant_list.json()] == ["Tenant B"]
    assert owner_list.json()[0]["conversation_id"] == owner_conversation["conversation_id"]


@pytest.mark.parametrize("token", ["other-owner-token", "other-tenant-token"])
def test_conversation_id_cannot_be_used_for_cross_owner_or_cross_tenant_access(
    conversation_api, token
):
    client, _, _ = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]

    read = client.get(f"/v1/conversations/{conversation_id}", headers=auth(token))
    append = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "try to append"},
        headers=auth(token),
    )
    delete = client.delete(
        f"/v1/conversations/{conversation_id}", headers=auth(token)
    )

    assert read.status_code == 404
    assert append.status_code == 404
    assert delete.status_code == 404
    assert client.get(
        f"/v1/conversations/{conversation_id}", headers=auth()
    ).status_code == 200


def test_public_api_cannot_forge_identity_or_assistant_role(conversation_api):
    client, _, _ = conversation_api

    forged_create = client.post(
        "/v1/conversations",
        json={"title": "forged", "tenant_id": "tenant-b", "owner_id": "victim"},
        headers=auth(),
    )
    conversation_id = client.post(
        "/v1/conversations", json={}, headers=auth()
    ).json()["conversation_id"]
    forged_message = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "forged assistant reply", "role": "assistant"},
        headers=auth(),
    )

    assert forged_create.status_code == 422
    assert forged_message.status_code == 422
    detail = client.get(
        f"/v1/conversations/{conversation_id}", headers=auth()
    ).json()
    assert detail["conversation"]["message_count"] == 0


def test_conversation_endpoints_enforce_separate_scopes(conversation_api):
    client, _, _ = conversation_api

    cannot_create = client.post(
        "/v1/conversations", json={}, headers=auth("conversation-read-only-token")
    )
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    cannot_append = client.post(
        f"/v1/conversations/{created['conversation_id']}/turns",
        json={"question": "not allowed"},
        headers=auth("conversation-read-only-token"),
    )
    cannot_delete = client.delete(
        f"/v1/conversations/{created['conversation_id']}",
        headers=auth("conversation-read-only-token"),
    )

    assert cannot_create.status_code == 403
    assert cannot_append.status_code == 403
    assert cannot_delete.status_code == 403


@pytest.mark.parametrize("endpoint", ["turns", "turns/stream"])
def test_conversation_turn_rejects_question_over_embedding_token_limit(
    tmp_path, endpoint
):
    class TokenAwareRetriever(RecordingRetriever):
        max_query_tokens = 3

        @staticmethod
        def count_query_tokens(query: str) -> int:
            return len(query.split())

    retriever = TokenAwareRetriever()
    store = SQLiteConversationStore(tmp_path / "query-token-budget.sqlite3")
    answerer = RecordingAnswerService()
    app = create_app(
        retriever,
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )

    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        conversation_id = created["conversation_id"]
        response = client.post(
            f"/v1/conversations/{conversation_id}/{endpoint}",
            json={"question": "this question has four words"},
            headers=auth(),
        )
        detail = store.get_conversation("tenant-a", "owner-1", conversation_id)

    assert response.status_code == 422
    assert "exceeding the model limit" in response.json()["detail"]
    assert retriever.requests == []
    assert answerer.calls == []
    assert detail.messages == []
    store.close()


def test_conversation_delete_hard_deletes_owned_history(conversation_api):
    client, _, _ = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]
    client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "sensitive history"},
        headers=auth(),
    )

    deleted = client.delete(
        f"/v1/conversations/{conversation_id}", headers=auth()
    )
    read_after_delete = client.get(
        f"/v1/conversations/{conversation_id}", headers=auth()
    )

    assert deleted.status_code == 204
    assert read_after_delete.status_code == 404


def test_conversation_memory_unconfigured_returns_service_unavailable(api_setup):
    client, _ = api_setup

    response = client.post("/v1/conversations", json={}, headers=auth())

    assert response.status_code == 503


def test_chat_turn_persists_user_and_verified_assistant_response(conversation_api):
    client, store, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]

    response = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "What is Redis eviction?"},
        headers=auth(),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["answer"]["status"] == "answered"
    assert body["user_message"]["role"] == "user"
    assert body["assistant_message"]["role"] == "assistant"
    assert "Redis eviction removes keys" in body["answer_markdown"]
    assert body["user_message"]["sequence"] == 1
    assert body["assistant_message"]["sequence"] == 2
    detail = store.get_conversation("tenant-a", "owner-1", conversation_id)
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    assert len(answerer.calls) == 1


@pytest.mark.parametrize(
    ("endpoint", "expected_status"),
    [("turns", 201), ("turns/stream", 200)],
)
def test_pii_alert_audit_is_persisted_for_sync_and_stream_turns(
    tmp_path, endpoint, expected_status
):
    file_stem = endpoint.replace("/", "-")
    conversation_store = SQLiteConversationStore(tmp_path / f"{file_stem}.sqlite3")
    audit_store = SQLiteUploadAuditStore(tmp_path / f"{file_stem}-audit.sqlite3")
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        conversation_store,
        PiiAlertAnswerService(),
        upload_audit_store=audit_store,
    )

    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        conversation_id = created["conversation_id"]
        response = client.post(
            f"/v1/conversations/{conversation_id}/{endpoint}",
            json={"question": "What is Redis eviction?"},
            headers=auth(),
        )

    assert response.status_code == expected_status
    event = audit_store._connection.execute(
        "SELECT request_id, tenant_id, owner_id, surface, resource_type, "
        "resource_id, alert_count, entity_count, entity_types_json "
        "FROM pii_security_audit_events"
    ).fetchone()
    assert event == (
        response.headers["x-request-id"],
        "tenant-a",
        "owner-1",
        "user_input",
        "conversation_turn",
        conversation_id,
        1,
        1,
        '["EMAIL_ADDRESS"]',
    )
    detail = conversation_store.get_conversation(
        "tenant-a", "owner-1", conversation_id
    )
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    audit_store.close()
    conversation_store.close()


def test_chat_turn_idempotency_replays_cached_response_without_regeneration(
    conversation_api,
):
    client, store, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]
    headers = {**auth(), "Idempotency-Key": "turn-request-001"}
    body = {"question": "What is Redis eviction?", "top_k": 5}

    first = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json=body,
        headers=headers,
    )
    replay = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json=body,
        headers=headers,
    )
    detail = store.get_conversation("tenant-a", "owner-1", conversation_id)

    assert first.status_code == 201
    assert replay.status_code == 200
    assert replay.headers["idempotency-replayed"] == "true"
    assert first.json()["idempotency_replayed"] is False
    assert replay.json()["idempotency_replayed"] is True
    assert first.json()["user_message"] == replay.json()["user_message"]
    assert first.json()["assistant_message"] == replay.json()["assistant_message"]
    assert first.json()["answer"] == replay.json()["answer"]
    assert len(answerer.calls) == 1
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    store.close()


def test_streamed_chat_turn_rejects_matching_request_while_in_flight(
    conversation_api,
):
    client, store, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]
    body = ConversationTurnRequest(question="What is Redis eviction?")
    key = "stream-request-in-flight"
    reservation = store.reserve_idempotent_turn(
        "tenant-a",
        "owner-1",
        conversation_id,
        key,
        _conversation_turn_request_hash(body),
    )

    response = client.post(
        f"/v1/conversations/{conversation_id}/turns/stream",
        json={"question": body.question},
        headers={**auth(), "Idempotency-Key": key},
    )
    detail = store.get_conversation("tenant-a", "owner-1", conversation_id)
    store.release_idempotent_turn(
        "tenant-a", "owner-1", conversation_id, key, reservation.claim_token
    )

    assert response.status_code == 409
    assert "already in progress" in response.json()["detail"]
    assert answerer.calls == []
    assert detail.messages == []
    store.close()


def test_chat_turn_idempotency_key_rejects_changed_request_body(conversation_api):
    client, store, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]
    headers = {**auth(), "Idempotency-Key": "turn-request-002"}

    first = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "What is Redis eviction?"},
        headers=headers,
    )
    conflict = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "What is Redis persistence?"},
        headers=headers,
    )
    detail = store.get_conversation("tenant-a", "owner-1", conversation_id)

    assert first.status_code == 201
    assert conflict.status_code == 409
    assert "different request" in conflict.json()["detail"]
    assert len(answerer.calls) == 1
    assert len(detail.messages) == 2
    store.close()


def test_chat_turn_replay_works_when_answer_service_is_unconfigured(tmp_path):
    store = SQLiteConversationStore(tmp_path / "idempotent-without-answerer.sqlite3")
    answerer = RecordingAnswerService()
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        conversation_id = created["conversation_id"]
        headers = {**auth(), "Idempotency-Key": "turn-request-003"}
        first = client.post(
            f"/v1/conversations/{conversation_id}/turns",
            json={"question": "What is Redis eviction?"},
            headers=headers,
        )
        app.state.answer_service = None
        replay = client.post(
            f"/v1/conversations/{conversation_id}/turns",
            json={"question": "What is Redis eviction?"},
            headers=headers,
        )

    assert first.status_code == 201
    assert replay.status_code == 200
    assert replay.json()["idempotency_replayed"] is True
    assert len(answerer.calls) == 1
    store.close()


def test_streamed_chat_turn_relays_progress_and_persists_only_verified_result(
    tmp_path,
):
    class ProgressAnswerService(RecordingAnswerService):
        def answer_stream(
            self,
            request,
            *,
            conversation_history,
            current_question,
        ):
            yield AnswerGenerationEvent("retrieval.started")
            result = self.answer(
                request,
                conversation_history=conversation_history,
                current_question=current_question,
            )
            yield AnswerGenerationEvent(
                "generation.progress", {"received_characters": 128}
            )
            yield AnswerGenerationEvent(
                "answer.verified", {"status": result.answer.status}, result
            )

    store = SQLiteConversationStore(tmp_path / "streamed-turn.sqlite3")
    answerer = ProgressAnswerService()
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        conversation_id = created["conversation_id"]
        response = client.post(
            f"/v1/conversations/{conversation_id}/turns/stream",
            json={"question": "What is Redis eviction?"},
            headers=auth(),
        )
        detail = store.get_conversation("tenant-a", "owner-1", conversation_id)

    assert response.status_code == 200
    event_names = [
        line.removeprefix("event: ")
        for line in response.text.splitlines()
        if line.startswith("event: ")
    ]
    assert event_names == [
        "turn.started",
        "retrieval.started",
        "generation.progress",
        "answer.verified",
        "turn.completed",
    ]
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "Redis eviction removes keys according to the configured policy." not in (
        response.text.split("event: turn.completed", maxsplit=1)[0]
    )
    assert "Redis eviction removes keys according to the configured policy." in (
        response.text.split("event: turn.completed", maxsplit=1)[1]
    )
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    store.close()


def test_streamed_chat_turn_failure_emits_error_and_saves_no_partial_messages(
    tmp_path,
):
    store = SQLiteConversationStore(tmp_path / "stream-failure.sqlite3")
    answerer = RecordingAnswerService(error=RuntimeError("provider secret detail"))
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        conversation_id = created["conversation_id"]
        response = client.post(
            f"/v1/conversations/{conversation_id}/turns/stream",
            json={"question": "What is Redis eviction?"},
            headers=auth(),
        )
        detail = store.get_conversation("tenant-a", "owner-1", conversation_id)

    assert response.status_code == 200
    assert "event: turn.error" in response.text
    assert '"code":"generation_failed"' in response.text
    assert "provider secret detail" not in response.text
    assert "event: turn.completed" not in response.text
    assert detail.messages == []
    store.close()


def test_streamed_chat_turn_replays_idempotent_result_without_regeneration(
    conversation_api,
):
    client, store, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]
    headers = {**auth(), "Idempotency-Key": "stream-request-001"}
    body = {"question": "What is Redis eviction?"}

    first = client.post(
        f"/v1/conversations/{conversation_id}/turns/stream",
        json=body,
        headers=headers,
    )
    replay = client.post(
        f"/v1/conversations/{conversation_id}/turns/stream",
        json=body,
        headers=headers,
    )
    detail = store.get_conversation("tenant-a", "owner-1", conversation_id)

    assert first.status_code == replay.status_code == 200
    assert "event: turn.replayed" in replay.text
    assert '"idempotency_replayed":true' in replay.text
    assert len(answerer.calls) == 1
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    store.close()


def test_streamed_chat_turn_disconnect_closes_generation_and_saves_nothing(tmp_path):
    class DisconnectableAnswerService(RecordingAnswerService):
        def __init__(self):
            super().__init__()
            self.stream_closed = False

        def answer_stream(
            self,
            request,
            *,
            conversation_history,
            current_question,
        ):
            try:
                yield AnswerGenerationEvent("generation.started")
                yield AnswerGenerationEvent(
                    "generation.progress", {"received_characters": 1}
                )
                result = self.answer(
                    request,
                    conversation_history=conversation_history,
                    current_question=current_question,
                )
                yield AnswerGenerationEvent(
                    "answer.verified", {"status": result.answer.status}, result
                )
            finally:
                self.stream_closed = True

    store = SQLiteConversationStore(tmp_path / "stream-disconnect.sqlite3")
    answerer = DisconnectableAnswerService()
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]
    stream_route = next(
        route
        for route in app.routes
        if getattr(route, "path", None)
        == "/v1/conversations/{conversation_id}/turns/stream"
    )
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": f"/v1/conversations/{conversation_id}/turns/stream",
            "headers": [],
            "query_string": b"",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 12345),
            "http_version": "1.1",
        }
    )
    request.state.request_id = "request-stream-disconnect"
    response = stream_route.endpoint(
        conversation_id=UUID(conversation_id),
        body=ConversationTurnRequest(question="What is Redis eviction?"),
        request=request,
        principal=StaticTokenVerifier().verify("owner-token"),
        store=store,
        answerer=answerer,
        idempotency_key="disconnect-retry-001",
    )

    async def disconnect_after_progress():
        iterator = response.body_iterator
        assert "event: turn.started" in await anext(iterator)
        assert "event: generation.started" in await anext(iterator)
        assert "event: generation.progress" in await anext(iterator)
        await iterator.aclose()

    asyncio.run(disconnect_after_progress())
    detail = store.get_conversation("tenant-a", "owner-1", conversation_id)
    reservations_after_disconnect = store._connection.execute(
        "SELECT COUNT(*) FROM conversation_turn_reservations"
    ).fetchone()[0]

    retry_response = stream_route.endpoint(
        conversation_id=UUID(conversation_id),
        body=ConversationTurnRequest(question="What is Redis eviction?"),
        request=request,
        principal=StaticTokenVerifier().verify("owner-token"),
        store=store,
        answerer=answerer,
        idempotency_key="disconnect-retry-001",
    )

    async def consume_retry():
        return "".join([event async for event in retry_response.body_iterator])

    retry_body = asyncio.run(consume_retry())
    final_detail = store.get_conversation("tenant-a", "owner-1", conversation_id)

    assert answerer.stream_closed is True
    assert detail.messages == []
    assert reservations_after_disconnect == 0
    assert "event: turn.completed" in retry_body
    assert [message.role for message in final_detail.messages] == ["user", "assistant"]
    store.close()


@pytest.mark.parametrize(
    "token",
    ["conversation-read-only-token", "conversation-no-documents-token"],
)
def test_streamed_chat_turn_requires_conversation_and_document_permissions(
    tmp_path, token
):
    store = SQLiteConversationStore(tmp_path / "stream-permissions.sqlite3")
    answerer = RecordingAnswerService()
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/conversations/00000000-0000-4000-8000-000000000000/turns/stream",
            json={"question": "What is Redis eviction?"},
            headers=auth(token),
        )

    assert response.status_code == 403
    assert answerer.calls == []
    store.close()


def test_follow_up_turn_uses_bounded_history_for_retrieval_and_generation(conversation_api):
    client, store, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()
    conversation_id = created["conversation_id"]

    first = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "How does Redis TTL work?"},
        headers=auth(),
    )
    second = client.post(
        f"/v1/conversations/{conversation_id}/turns",
        json={"question": "What about eviction?"},
        headers=auth(),
    )

    assert first.status_code == 201
    assert second.status_code == 201
    request, history, current_question = answerer.calls[1]
    assert "How does Redis TTL work?" in request.query
    assert "Redis eviction removes keys" in request.query
    assert request.query.endswith("Current question: What about eviction?")
    assert request.tenant_id == "tenant-a"
    assert request.owner_id == "owner-1"
    assert [message.role for message in history] == ["user", "assistant"]
    assert current_question == "What about eviction?"
    detail = store.get_conversation("tenant-a", "owner-1", conversation_id)
    assert detail.conversation.message_count == 4


@pytest.mark.parametrize("token", ["other-owner-token", "other-tenant-token"])
def test_chat_turn_cannot_access_another_principals_conversation(conversation_api, token):
    client, _, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()

    response = client.post(
        f"/v1/conversations/{created['conversation_id']}/turns",
        json={"question": "steal the conversation"},
        headers=auth(token),
    )

    assert response.status_code == 404
    assert answerer.calls == []


def test_chat_turn_provider_failure_does_not_persist_partial_messages(tmp_path):
    store = SQLiteConversationStore(tmp_path / "provider-failure.sqlite3")
    answerer = RecordingAnswerService(error=RuntimeError("provider unavailable"))
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        response = client.post(
            f"/v1/conversations/{created['conversation_id']}/turns",
            json={"question": "What is Redis eviction?"},
            headers=auth(),
        )
        detail = store.get_conversation(
            "tenant-a", "owner-1", created["conversation_id"]
        )

    assert response.status_code == 502
    assert "provider unavailable" not in response.text
    assert detail.messages == []
    store.close()


def test_chat_turn_persists_abstention_without_making_up_claims(tmp_path):
    store = SQLiteConversationStore(tmp_path / "abstention.sqlite3")
    answerer = RecordingAnswerService(abstain=True)
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        response = client.post(
            f"/v1/conversations/{created['conversation_id']}/turns",
            json={"question": "What is Redis eviction?"},
            headers=auth(),
        )
        detail = store.get_conversation(
            "tenant-a", "owner-1", created["conversation_id"]
        )

    assert response.status_code == 201
    body = response.json()
    assert body["answer"]["status"] == "abstained"
    assert body["answer"]["claims"] == []
    assert "not calibrated" in body["answer_markdown"]
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    store.close()


def test_chat_turn_rejects_answer_without_semantic_verification(tmp_path):
    class UnverifiedAnswerService(RecordingAnswerService):
        def answer(self, request, *, conversation_history, current_question):
            response = super().answer(
                request,
                conversation_history=conversation_history,
                current_question=current_question,
            )
            return response.model_copy(update={"semantic_verification": None})

    store = SQLiteConversationStore(tmp_path / "unverified-answer.sqlite3")
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        UnverifiedAnswerService(),
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        response = client.post(
            f"/v1/conversations/{created['conversation_id']}/turns",
            json={"question": "What is Redis eviction?"},
            headers=auth(),
        )
        detail = store.get_conversation(
            "tenant-a", "owner-1", created["conversation_id"]
        )

    assert response.status_code == 502
    assert detail.messages == []
    store.close()


def test_chat_turn_reports_when_older_history_was_truncated(tmp_path):
    store = SQLiteConversationStore(
        tmp_path / "truncated-history.sqlite3",
        max_history_messages=1,
        max_history_characters=16_000,
    )
    answerer = RecordingAnswerService()
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
        answerer,
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        conversation_id = created["conversation_id"]
        first = client.post(
            f"/v1/conversations/{conversation_id}/turns",
            json={"question": "First question"},
            headers=auth(),
        )
        second = client.post(
            f"/v1/conversations/{conversation_id}/turns",
            json={"question": "A follow-up"},
            headers=auth(),
        )

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json()["history_truncated"] is True
    assert len(answerer.calls[1][1]) == 1
    assert answerer.calls[1][1][0].role == "assistant"
    store.close()


def test_chat_turn_requires_both_read_and_write_permissions(conversation_api):
    client, _, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()

    response = client.post(
        f"/v1/conversations/{created['conversation_id']}/turns",
        json={"question": "What about eviction?"},
        headers=auth("conversation-read-only-token"),
    )

    assert response.status_code == 403
    assert answerer.calls == []


def test_chat_turn_returns_service_unavailable_when_answer_service_is_not_configured(
    tmp_path,
):
    store = SQLiteConversationStore(tmp_path / "no-answer-service.sqlite3")
    app = create_app(
        RecordingRetriever(),
        StaticTokenVerifier(),
        TenantOwnerDocumentPolicy(),
        store,
    )
    with TestClient(app) as client:
        created = client.post("/v1/conversations", json={}, headers=auth()).json()
        response = client.post(
            f"/v1/conversations/{created['conversation_id']}/turns",
            json={"question": "What about eviction?"},
            headers=auth(),
        )

    assert response.status_code == 503
    assert store.get_conversation(
        "tenant-a", "owner-1", created["conversation_id"]
    ).messages == []
    store.close()


def test_chat_turn_also_requires_document_search_permission(conversation_api):
    client, _, answerer = conversation_api
    created = client.post("/v1/conversations", json={}, headers=auth()).json()

    response = client.post(
        f"/v1/conversations/{created['conversation_id']}/turns",
        json={"question": "What about eviction?"},
        headers=auth("conversation-no-documents-token"),
    )

    assert response.status_code == 403
    assert answerer.calls == []
