from qdrant_client import QdrantClient

from backend.ingestion.chunking.schema import Chunk
from backend.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalHit,
    RetrievalRequest,
    RetrievalResponse,
)
from backend.vectorstore import QdrantVectorStore


class FakeEncoder:
    max_query_tokens = 512

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in queries]

    @staticmethod
    def count_query_tokens(query: str) -> int:
        return len(query.split())


class RecordingRetriever:
    def __init__(self, hits: list[RetrievalHit]) -> None:
        self.hits = hits
        self.requests: list[RetrievalRequest] = []

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.requests.append(request)
        hits = [
            hit.model_copy(update={"rank": rank})
            for rank, hit in enumerate(self.hits[: request.top_k], start=1)
        ]
        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id * 64,
        document_id="doc-1",
        chunk_index=0,
        filename=f"{chunk_id}.txt",
        file_type="txt",
        content=text,
        page_number=None,
        start_char=0,
        end_char=len(text),
        token_count=max(1, len(text.split())),
        tokenizer="test",
        metadata={"source_path": f"{chunk_id}.txt"},
    )


def make_hit(chunk_id: str, rank: int) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        chunk_id=chunk_id,
        document_id="doc-1",
        filename=f"{chunk_id}.txt",
        file_type="txt",
        text=f"Text for {chunk_id}",
        chunk_index=0,
        score=0.5,
        citation=f"{chunk_id}.txt",
        start_char=0,
        end_char=10,
    )


def test_hybrid_retriever_combines_dense_and_bm25_candidates():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "hybrid_test", vector_size=2)
    chunks = [
        make_chunk("a", "Qdrant stores dense vector embeddings"),
        make_chunk("b", "BM25 exact lexical search finds Qdrant identifiers"),
        make_chunk("c", "The service supports retrieval filters"),
    ]
    store.upsert(chunks, [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    dense = DenseRetriever(FakeEncoder(), store)
    sparse = BM25Retriever(chunks)
    hybrid = HybridRetriever(dense, sparse, candidate_k=3)

    assert hybrid.max_query_tokens == 512
    assert hybrid.count_query_tokens("dense query tokens") == 3

    response = hybrid.retrieve(
        RetrievalRequest(query="Qdrant retrieval", top_k=2)
    )

    assert response.result_count == 2
    assert all(hit.score_type == "rrf" for hit in response.results)
    assert [hit.rank for hit in response.results] == [1, 2]
    client.close()


def test_hybrid_uses_a_larger_candidate_pool_then_returns_requested_top_k():
    dense = RecordingRetriever([make_hit("a", 1), make_hit("b", 2)])
    sparse = RecordingRetriever([make_hit("b", 1), make_hit("c", 2)])
    hybrid = HybridRetriever(dense, sparse, candidate_k=2)

    response = hybrid.retrieve(
        RetrievalRequest(
            query="query",
            top_k=1,
            document_ids=["doc-1"],
            tenant_id="tenant-a",
            owner_id="user-1",
        )
    )

    assert response.result_count == 1
    assert dense.requests[0].top_k == 2
    assert sparse.requests[0].top_k == 2
    assert dense.requests[0].document_ids == ["doc-1"]
    assert sparse.requests[0].document_ids == ["doc-1"]
    assert dense.requests[0].tenant_id == "tenant-a"
    assert sparse.requests[0].tenant_id == "tenant-a"
    assert dense.requests[0].owner_id == "user-1"
    assert sparse.requests[0].owner_id == "user-1"


def test_hybrid_default_candidate_depth_is_ten():
    dense = RecordingRetriever([make_hit("a", 1)])
    sparse = RecordingRetriever([make_hit("b", 1)])
    hybrid = HybridRetriever(dense, sparse)

    hybrid.retrieve(RetrievalRequest(query="query", top_k=1))

    assert dense.requests[0].top_k == 10
    assert sparse.requests[0].top_k == 10


def test_hybrid_empty_allow_list_fails_closed_without_calling_branches():
    dense = RecordingRetriever([make_hit("a", 1)])
    sparse = RecordingRetriever([make_hit("b", 1)])
    hybrid = HybridRetriever(dense, sparse)

    response = hybrid.retrieve(
        RetrievalRequest(query="query", document_ids=[])
    )

    assert response.results == []
    assert dense.requests == []
    assert sparse.requests == []


def test_hybrid_rejects_candidate_pool_out_of_bounds():
    dense = RecordingRetriever([])
    sparse = RecordingRetriever([])

    try:
        HybridRetriever(dense, sparse, candidate_k=51)
    except ValueError as exc:
        assert "candidate_k" in str(exc)
    else:
        raise AssertionError("Expected invalid candidate_k to fail")