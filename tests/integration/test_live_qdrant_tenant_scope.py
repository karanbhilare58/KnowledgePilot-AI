"""Opt-in tenant-scope test against a real Qdrant HTTP endpoint.

Set QDRANT_TEST_URL and QDRANT_TEST_API_KEY to run. The test proves server-side
API-key enforcement and creates/deletes only its own temporary collection; it
never reads or modifies the application collection.
"""

from __future__ import annotations

import os
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from backend.api.runtime import validate_qdrant_url
from backend.api.scope import TenantOwnerDocumentPolicy
from backend.api.security import AuthenticatedPrincipal
from backend.ingestion.chunking.schema import Chunk
from backend.retrieval import DenseRetriever, RetrievalRequest
from backend.vectorstore import QdrantVectorStore

QDRANT_TEST_URL = os.getenv("QDRANT_TEST_URL", "").strip()
pytestmark = pytest.mark.skipif(
    not QDRANT_TEST_URL,
    reason="Set QDRANT_TEST_URL to run the live Qdrant integration test",
)


class FixedQueryEncoder:
    """Deterministic query encoder; no model download is needed for this test."""

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in queries]


def make_chunk(
    key: str,
    document_id: str,
    tenant_id: str | None,
    owner_id: str | None,
) -> Chunk:
    text = f"Live Qdrant scope fixture for {document_id}."
    return Chunk(
        chunk_id=key * 64,
        document_id=document_id,
        chunk_index=0,
        filename=f"{document_id}.txt",
        file_type="txt",
        content=text,
        tenant_id=tenant_id,
        owner_id=owner_id,
        page_number=None,
        start_char=0,
        end_char=len(text),
        token_count=6,
        tokenizer="integration-test",
        metadata={},
    )


def assert_qdrant_rejects_credentials(url: str) -> None:
    """Require the server to reject both anonymous and incorrect API keys."""

    invalid_key = f"invalid-{uuid4().hex}"
    for candidate_key in (None, invalid_key):
        client = QdrantClient(
            url=url,
            api_key=candidate_key,
            prefer_grpc=False,
            timeout=15,
        )
        try:
            with pytest.raises(UnexpectedResponse) as response:
                client.get_collections()
            assert response.value.status_code in {401, 403}, (
                "Qdrant must reject anonymous and incorrect API-key requests "
                "with HTTP 401 or 403"
            )
        finally:
            client.close()


def test_live_qdrant_applies_tenant_and_owner_scope_filters():
    qdrant_test_api_key = os.getenv("QDRANT_TEST_API_KEY", "").strip()
    if not qdrant_test_api_key:
        pytest.fail(
            "Set QDRANT_TEST_API_KEY; this live security test requires server-side authentication"
        )
    qdrant_test_url = validate_qdrant_url(
        QDRANT_TEST_URL,
        api_key=qdrant_test_api_key,
    )
    assert_qdrant_rejects_credentials(qdrant_test_url)
    client = QdrantClient(
        url=qdrant_test_url,
        api_key=qdrant_test_api_key,
        prefer_grpc=False,
        timeout=15,
    )
    collection_name = f"kp_scope_it_{uuid4().hex[:16]}"
    collection_created = False

    try:
        if client.collection_exists(collection_name):
            raise RuntimeError("Refusing to reuse a pre-existing test collection")

        store = QdrantVectorStore(client, collection_name, vector_size=3)
        store.ensure_collection()
        collection_created = True
        store.upsert(
            [
                make_chunk("a", "tenant-a-owner-1", "tenant-a", "owner-1"),
                make_chunk("b", "tenant-a-owner-2", "tenant-a", "owner-2"),
                make_chunk("c", "tenant-b-owner-1", "tenant-b", "owner-1"),
                make_chunk("d", "tenant-b-owner-2", "tenant-b", "owner-2"),
                make_chunk("e", "legacy-unscoped", None, None),
            ],
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
        )

        retriever = DenseRetriever(FixedQueryEncoder(), store)
        policy = TenantOwnerDocumentPolicy()

        owner_scope = policy.authorize(
            AuthenticatedPrincipal(
                subject="owner-1",
                tenant_id="tenant-a",
                scopes=frozenset({"documents:read"}),
            )
        )

        other_owner_scope = policy.authorize(
            AuthenticatedPrincipal(
                subject="owner-2",
                tenant_id="tenant-a",
                scopes=frozenset({"documents:read"}),
            )
        )
        other_owner_results = retriever.retrieve(
            RetrievalRequest(
                query="find the live fixture",
                tenant_id=other_owner_scope.tenant_id,
                owner_id=other_owner_scope.owner_id,
                top_k=10,
            )
        )
        owner_results = retriever.retrieve(
            RetrievalRequest(
                query="find the live fixture",
                tenant_id=owner_scope.tenant_id,
                owner_id=owner_scope.owner_id,
                top_k=10,
            )
        )

        tenant_scope = policy.authorize(
            AuthenticatedPrincipal(
                subject="tenant-a-reader",
                tenant_id="tenant-a",
                scopes=frozenset({"documents:read", "documents:read:any"}),
            )
        )
        tenant_results = retriever.retrieve(
            RetrievalRequest(
                query="find the live fixture",
                tenant_id=tenant_scope.tenant_id,
                owner_id=tenant_scope.owner_id,
                top_k=10,
            )
        )

        other_tenant_scope = policy.authorize(
            AuthenticatedPrincipal(
                subject="owner-1",
                tenant_id="tenant-b",
                scopes=frozenset({"documents:read"}),
            )
        )
        other_tenant_results = retriever.retrieve(
            RetrievalRequest(
                query="find the live fixture",
                tenant_id=other_tenant_scope.tenant_id,
                owner_id=other_tenant_scope.owner_id,
                top_k=10,
            )
        )

        assert {hit.document_id for hit in owner_results.results} == {
            "tenant-a-owner-1"
        }
        assert {hit.document_id for hit in other_owner_results.results} == {
            "tenant-a-owner-2"
        }
        assert {hit.document_id for hit in tenant_results.results} == {
            "tenant-a-owner-1",
            "tenant-a-owner-2",
        }
        assert {hit.document_id for hit in other_tenant_results.results} == {
            "tenant-b-owner-1"
        }
        assert all(hit.metadata == {} for hit in owner_results.results)
        assert all(hit.metadata == {} for hit in other_owner_results.results)
        assert all(hit.metadata == {} for hit in tenant_results.results)
        assert all(hit.metadata == {} for hit in other_tenant_results.results)
    finally:
        if collection_created:
            client.delete_collection(collection_name)
        client.close()
