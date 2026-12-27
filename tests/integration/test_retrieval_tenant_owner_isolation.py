"""End-to-end tenant/owner isolation across composed retrieval strategies.

The fixture deliberately reuses one document ID across tenants and owners.
Only the trusted request filters distinguish which passages may be returned.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from qdrant_client import QdrantClient

from backend.ingestion.chunking.schema import Chunk
from backend.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    QueryRefinementResult,
    QueryRefinementRetriever,
    RerankingRetriever,
    RetrievalRequest,
)
from backend.vectorstore import QdrantVectorStore


class FixedQueryEncoder:
    max_query_tokens = 64
    model_name = "tenant-isolation-test"
    query_instruction = None

    def __init__(self) -> None:
        self.calls: list[str] = []

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        self.calls.extend(queries)
        return [[1.0, 0.0, 0.0] for _ in queries]

    @staticmethod
    def count_query_tokens(query: str) -> int:
        return len(query.split())


class FixedQueryRefiner:
    def __init__(self) -> None:
        self.calls = 0

    def refine(self, query, initial_results, *, max_queries: int):
        self.calls += 1
        return QueryRefinementResult(queries=["needle"][:max_queries])


class FixedPassageScorer:
    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls += 1
        return [1.0 - index / 100 for index in range(len(passages))]


def make_chunk(
    chunk_id: str,
    *,
    filename: str,
    tenant_id: str | None,
    owner_id: str | None,
) -> Chunk:
    content = "needle evidence shared across tenant and owner boundaries"
    return Chunk(
        chunk_id=chunk_id * 64,
        document_id="collision-doc",
        chunk_index=0,
        filename=filename,
        file_type="txt",
        content=content,
        tenant_id=tenant_id,
        owner_id=owner_id,
        page_number=None,
        start_char=0,
        end_char=len(content),
        token_count=len(content.split()),
        tokenizer="test-tokenizer",
        metadata={"source_path": filename},
    )


@pytest.fixture
def retrieval_environment():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "tenant_owner_composed_test", vector_size=3)
    chunks = [
        make_chunk(
            "a",
            filename="tenant-a-owner-1.txt",
            tenant_id="tenant-a",
            owner_id="owner-1",
        ),
        make_chunk(
            "b",
            filename="tenant-a-owner-2.txt",
            tenant_id="tenant-a",
            owner_id="owner-2",
        ),
        make_chunk(
            "c",
            filename="tenant-b-owner-1.txt",
            tenant_id="tenant-b",
            owner_id="owner-1",
        ),
        make_chunk(
            "d",
            filename="legacy-unscoped.txt",
            tenant_id=None,
            owner_id=None,
        ),
    ]
    store.upsert(chunks, [[1.0, 0.0, 0.0] for _ in chunks])
    encoder = FixedQueryEncoder()
    dense = DenseRetriever(encoder, store)
    lexical = BM25Retriever(chunks)
    hybrid = HybridRetriever(dense, lexical, candidate_k=10)

    yield {
        "client": client,
        "encoder": encoder,
        "dense": dense,
        "lexical": lexical,
        "hybrid": hybrid,
    }
    client.close()


def build_retriever(strategy: str, environment: dict[str, object]):
    dense = environment["dense"]
    lexical = environment["lexical"]
    hybrid = environment["hybrid"]
    refiner = FixedQueryRefiner()
    scorer = FixedPassageScorer()

    if strategy == "dense":
        retriever = dense
    elif strategy == "bm25":
        retriever = lexical
    elif strategy == "hybrid":
        retriever = hybrid
    elif strategy == "refinement":
        retriever = QueryRefinementRetriever(hybrid, refiner, candidate_k=10)
    elif strategy == "reranking":
        retriever = RerankingRetriever(hybrid, scorer, candidate_k=10)
    elif strategy == "composed":
        reranked = RerankingRetriever(hybrid, scorer, candidate_k=10)
        retriever = QueryRefinementRetriever(reranked, refiner, candidate_k=10)
    else:
        raise AssertionError(f"Unknown retrieval strategy: {strategy}")

    return retriever, refiner, scorer


@pytest.mark.parametrize(
    "strategy",
    ["dense", "bm25", "hybrid", "refinement", "reranking", "composed"],
)
@pytest.mark.parametrize(
    ("tenant_id", "owner_id", "expected_filenames"),
    [
        ("tenant-a", "owner-1", {"tenant-a-owner-1.txt"}),
        (
            "tenant-a",
            None,
            {"tenant-a-owner-1.txt", "tenant-a-owner-2.txt"},
        ),
        ("tenant-b", "owner-1", {"tenant-b-owner-1.txt"}),
    ],
)
def test_retrieval_strategies_isolate_colliding_document_ids(
    retrieval_environment,
    strategy: str,
    tenant_id: str,
    owner_id: str | None,
    expected_filenames: set[str],
):
    retriever, _, _ = build_retriever(strategy, retrieval_environment)

    response = retriever.retrieve(
        RetrievalRequest(
            query="needle evidence",
            top_k=10,
            tenant_id=tenant_id,
            owner_id=owner_id,
            document_ids=["collision-doc"],
        )
    )

    assert {hit.filename for hit in response.results} == expected_filenames
    assert response.result_count == len(expected_filenames)
    assert all(hit.document_id == "collision-doc" for hit in response.results)


@pytest.mark.parametrize(
    "strategy",
    ["dense", "bm25", "hybrid", "refinement", "reranking", "composed"],
)
def test_retrieval_strategies_fail_closed_for_empty_document_scope(
    retrieval_environment,
    strategy: str,
):
    retriever, refiner, scorer = build_retriever(strategy, retrieval_environment)

    response = retriever.retrieve(
        RetrievalRequest(
            query="needle evidence",
            tenant_id="tenant-a",
            owner_id="owner-1",
            document_ids=[],
        )
    )

    assert response.results == []
    assert response.result_count == 0
    assert refiner.calls == 0
    assert scorer.calls == 0
    assert retrieval_environment["encoder"].calls == []
