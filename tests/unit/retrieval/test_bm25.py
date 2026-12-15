import pytest

from backend.ingestion.chunking.schema import Chunk
from backend.retrieval import BM25Index, BM25Retriever, RetrievalRequest


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    document_id: str = "doc-1",
    file_type: str = "txt",
    tenant_id: str | None = None,
    owner_id: str | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id * 64,
        document_id=document_id,
        chunk_index=0,
        filename=f"{chunk_id}.txt",
        file_type=file_type,
        content=text,
        tenant_id=tenant_id,
        owner_id=owner_id,
        page_number=None,
        start_char=0,
        end_char=len(text),
        token_count=max(1, len(text.split())),
        tokenizer="test",
        metadata={"source_path": f"{chunk_id}.txt"},
    )


def test_bm25_ranks_exact_technical_terms_first():
    chunks = [
        make_chunk("a", "A vector database stores dense vectors."),
        make_chunk("b", "Qdrant payload filters support exact search."),
        make_chunk("c", "FastAPI handles request validation."),
    ]
    index = BM25Index(chunks)

    results = index.search("Qdrant payload filters", top_k=3)

    assert results[0].chunk.chunk_id == "b" * 64
    assert len(results) == 1  # Non-matching chunks are not zero-score fillers.


def test_bm25_is_case_insensitive_and_retains_identifiers():
    chunks = [
        make_chunk("a", "Configure HF_TOKEN before using the HuggingFace client."),
        make_chunk("b", "Configure a database connection string."),
    ]
    index = BM25Index(chunks)

    results = index.search("hf_token HUGGINGFACE")

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "a" * 64


def test_bm25_omits_documents_without_lexical_overlap():
    index = BM25Index([make_chunk("a", "Qdrant vector search")])

    assert index.search("unrelated meteorology terminology") == []
    assert index.search("!!!") == []


def test_bm25_supports_document_and_file_type_filters():
    chunks = [
        make_chunk("a", "Qdrant vector search", document_id="doc-a"),
        make_chunk(
            "b",
            "Qdrant vector search",
            document_id="doc-b",
            file_type="pdf",
        ),
    ]
    index = BM25Index(chunks)

    by_document = index.search("Qdrant search", document_ids=["doc-b"])
    by_type = index.search("Qdrant search", file_types=["pdf"])

    assert [match.chunk.document_id for match in by_document] == ["doc-b"]
    assert [match.chunk.file_type for match in by_type] == ["pdf"]


def test_bm25_retriever_returns_shared_citations_and_score_type():
    chunk = make_chunk("a", "Qdrant payload filtering", file_type="pdf").model_copy(
        update={"page_number": 3, "filename": "guide.pdf"}
    )
    retriever = BM25Retriever([chunk])

    response = retriever.retrieve(RetrievalRequest(query="Qdrant payload"))

    assert response.result_count == 1
    assert response.results[0].citation == "guide.pdf, p. 3"
    assert response.results[0].score_type == "bm25"


def test_bm25_rejects_invalid_parameters_and_queries():
    chunk = make_chunk("a", "Qdrant search")
    with pytest.raises(ValueError, match="k1"):
        BM25Index([chunk], k1=0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        BM25Index([chunk], b=1.5)
    with pytest.raises(ValueError, match="top_k"):
        BM25Index([chunk]).search("Qdrant", top_k=0)


def test_bm25_enforces_tenant_and_owner_filters():
    chunks = [
        make_chunk(
            "a", "tenant filtering finds Qdrant documents",
            tenant_id="tenant-a", owner_id="user-1",
        ),
        make_chunk(
            "b", "tenant filtering finds Qdrant documents",
            tenant_id="tenant-a", owner_id="user-2",
        ),
        make_chunk(
            "c", "tenant filtering finds Qdrant documents",
            tenant_id="tenant-b", owner_id="user-1",
        ),
    ]
    index = BM25Index(chunks)

    owner_results = index.search(
        "tenant filtering Qdrant",
        tenant_id="tenant-a",
        owner_id="user-1",
    )
    tenant_results = index.search("tenant filtering Qdrant", tenant_id="tenant-a")

    assert [match.chunk.chunk_id for match in owner_results] == ["a" * 64]
    assert {match.chunk.chunk_id for match in tenant_results} == {
        "a" * 64,
        "b" * 64,
    }


def test_bm25_retriever_passes_security_filters_from_retrieval_request():
    chunks = [
        make_chunk(
            "a", "Qdrant tenant scoped search",
            tenant_id="tenant-a", owner_id="user-1",
        ),
        make_chunk(
            "b", "Qdrant tenant scoped search",
            tenant_id="tenant-b", owner_id="user-1",
        ),
    ]
    retriever = BM25Retriever(chunks)

    response = retriever.retrieve(
        RetrievalRequest(
            query="Qdrant tenant scoped",
            tenant_id="tenant-a",
            owner_id="user-1",
        )
    )

    assert [hit.document_id for hit in response.results] == ["doc-1"]
    assert response.results[0].metadata == {"source_path": "a.txt"}