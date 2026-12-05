import pytest
from qdrant_client import QdrantClient

from backend.ingestion.chunking.schema import Chunk
from backend.retrieval import DenseRetriever, RetrievalRequest
from backend.vectorstore import QdrantVectorStore


class FakeEncoder:
    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = vector or [1.0, 0.0, 0.0]
        self.calls: list[str] = []

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        self.calls.extend(queries)
        return [self.vector for _ in queries]


def make_chunk(
    chunk_id: str,
    document_id: str,
    filename: str,
    file_type: str,
    page_number: int | None,
) -> Chunk:
    content = f"Evidence from {filename}"
    return Chunk(
        chunk_id=chunk_id * 64,
        document_id=document_id,
        chunk_index=0,
        filename=filename,
        file_type=file_type,
        content=content,
        page_number=page_number,
        start_char=0,
        end_char=len(content),
        token_count=4,
        tokenizer="test-tokenizer",
        metadata={"source_path": filename},
    )


@pytest.fixture
def retrieval_setup():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "retrieval_test", vector_size=3)
    chunks = [
        make_chunk("a", "doc-pdf", "manual.pdf", "pdf", 7),
        make_chunk("b", "doc-text", "notes.txt", "txt", None),
        make_chunk("c", "doc-other", "other.pdf", "pdf", 2),
    ]
    store.upsert(
        chunks,
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
        ],
    )
    encoder = FakeEncoder()
    retriever = DenseRetriever(encoder, store)
    yield retriever, encoder
    client.close()


def test_retrieves_ranked_hits_with_pdf_citations(retrieval_setup):
    retriever, _ = retrieval_setup

    response = retriever.retrieve(RetrievalRequest(query="find evidence", top_k=2))

    assert response.result_count == 2
    assert response.results[0].filename == "manual.pdf"
    assert response.results[0].citation == "manual.pdf, p. 7"
    assert response.results[0].rank == 1
    assert response.results[0].score >= response.results[1].score
    assert response.results[0].text == "Evidence from manual.pdf"


def test_non_pdf_citation_does_not_invent_a_page_number(retrieval_setup):
    retriever, _ = retrieval_setup

    response = retriever.retrieve(
        RetrievalRequest(query="find notes", document_ids=["doc-text"])
    )

    assert response.result_count == 1
    assert response.results[0].citation == "notes.txt"
    assert response.results[0].page_number is None


def test_document_id_filter_limits_results(retrieval_setup):
    retriever, _ = retrieval_setup

    response = retriever.retrieve(
        RetrievalRequest(query="find evidence", document_ids=["doc-other"])
    )

    assert [hit.document_id for hit in response.results] == ["doc-other"]


def test_file_type_filter_limits_results(retrieval_setup):
    retriever, _ = retrieval_setup

    response = retriever.retrieve(
        RetrievalRequest(query="find evidence", file_types=[".TXT"])
    )

    assert [hit.file_type for hit in response.results] == ["txt"]


def test_empty_document_allow_list_fails_closed_before_embedding(retrieval_setup):
    retriever, encoder = retrieval_setup

    response = retriever.retrieve(
        RetrievalRequest(query="find evidence", document_ids=[])
    )

    assert response.result_count == 0
    assert response.results == []
    assert encoder.calls == []


def test_empty_file_type_filter_returns_no_results(retrieval_setup):
    retriever, encoder = retrieval_setup

    response = retriever.retrieve(
        RetrievalRequest(query="find evidence", file_types=[])
    )

    assert response.result_count == 0
    assert encoder.calls == []


def test_score_threshold_can_remove_low_similarity_results(retrieval_setup):
    retriever, _ = retrieval_setup

    response = retriever.retrieve(
        RetrievalRequest(query="find evidence", score_threshold=0.9, top_k=5)
    )

    assert [hit.document_id for hit in response.results] == ["doc-pdf"]


def test_invalid_query_and_top_k_are_rejected():
    with pytest.raises(ValueError, match="whitespace"):
        RetrievalRequest(query="   ")
    with pytest.raises(ValueError):
        RetrievalRequest(query="question", top_k=0)
    with pytest.raises(ValueError):
        RetrievalRequest(query="question", top_k=51)


def test_no_indexed_points_returns_empty_response():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "empty_retrieval", vector_size=3)
    retriever = DenseRetriever(FakeEncoder(), store)

    response = retriever.retrieve(RetrievalRequest(query="nothing indexed"))

    assert response.result_count == 0
    assert response.results == []
    client.close()