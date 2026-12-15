import pytest
from fastapi.testclient import TestClient

from backend.api import (
    AuthenticatedPrincipal,
    AuthenticationError,
    TenantOwnerDocumentPolicy,
    apply_principal_scope,
    create_app,
)
from backend.ingestion.schema import Document
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse


class StaticTokenVerifier:
    def verify(self, token: str) -> AuthenticatedPrincipal:
        if token == "owner-token":
            return AuthenticatedPrincipal(
                subject="owner-1",
                tenant_id="tenant-a",
                scopes=frozenset({"documents:read"}),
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
        raise AuthenticationError("invalid token")


class RecordingRetriever:
    def __init__(self):
        self.requests: list[RetrievalRequest] = []

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.requests.append(request)
        return RetrievalResponse(query=request.query, result_count=0, results=[])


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