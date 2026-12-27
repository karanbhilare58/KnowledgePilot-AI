import pytest
from qdrant_client import QdrantClient, models

from backend.ingestion.chunking.schema import Chunk
from backend.vectorstore import QdrantVectorStore


def make_chunk(chunk_id: str = "a" * 64) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="document-123",
        chunk_index=0,
        filename="manual.pdf",
        file_type="pdf",
        content="Qdrant stores dense vectors.",
        page_number=4,
        start_char=0,
        end_char=29,
        token_count=5,
        tokenizer="test-tokenizer",
        metadata={"source_path": "manual.pdf"},
    )


def test_qdrant_store_creates_upserts_and_searches_points():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "test_chunks", vector_size=3)

    store.upsert([make_chunk()], [[1.0, 0.0, 0.0]])
    results = store.search([1.0, 0.0, 0.0], limit=1)

    assert len(results) == 1
    assert results[0].payload["text"] == "Qdrant stores dense vectors."
    assert results[0].payload["page_number"] == 4
    assert results[0].payload["metadata"]["source_path"] == "manual.pdf"
    assert results[0].payload["tenant_id"] is None
    assert results[0].payload["owner_id"] is None
    assert results[0].score == pytest.approx(1.0)
    client.close()


def test_qdrant_upsert_is_idempotent_for_same_chunk_id():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "test_chunks", vector_size=2)
    chunk = make_chunk()

    store.upsert([chunk], [[1.0, 0.0]])
    store.upsert([chunk], [[0.0, 1.0]])

    assert client.count("test_chunks").count == 1
    client.close()


def test_qdrant_store_rejects_wrong_vector_dimensions():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "test_chunks", vector_size=3)

    with pytest.raises(ValueError, match="expected 3"):
        store.upsert([make_chunk()], [[1.0, 0.0]])
    client.close()


def test_qdrant_store_rejects_collection_dimension_mismatch():
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="wrong_dimension",
        vectors_config=models.VectorParams(
            size=4,
            distance=models.Distance.COSINE,
        ),
    )
    store = QdrantVectorStore(client, "wrong_dimension", vector_size=3)

    with pytest.raises(ValueError, match="vector size is 4"):
        store.ensure_collection()
    client.close()


def test_qdrant_search_rejects_wrong_query_vector_dimension():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "test_chunks", vector_size=3)

    with pytest.raises(ValueError, match="expected 3"):
        store.search([1.0, 0.0], limit=1)
    client.close()


def test_qdrant_store_deletes_document_only_inside_tenant_and_owner_scope():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "test_chunks", vector_size=2)
    first_chunk = make_chunk("a" * 64).model_copy(
        update={"tenant_id": "tenant-a", "owner_id": "owner-1"}
    )
    second_chunk = make_chunk("b" * 64).model_copy(
        update={
            "document_id": "another-document",
            "tenant_id": "tenant-a",
            "owner_id": "owner-1",
        }
    )
    same_document_other_tenant = make_chunk("c" * 64).model_copy(
        update={"tenant_id": "tenant-b", "owner_id": "owner-1"}
    )
    same_document_other_owner = make_chunk("d" * 64).model_copy(
        update={"tenant_id": "tenant-a", "owner_id": "owner-2"}
    )

    store.upsert(
        [
            first_chunk,
            second_chunk,
            same_document_other_tenant,
            same_document_other_owner,
        ],
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [-1.0, 0.0]],
    )
    store.delete_by_document_id(
        "document-123",
        tenant_id="tenant-a",
        owner_id="owner-1",
    )

    assert client.count("test_chunks").count == 3
    remaining = store.search([1.0, 0.0], limit=10)
    assert {
        (point.payload["document_id"], point.payload["tenant_id"], point.payload["owner_id"])
        for point in remaining
    } == {
        ("another-document", "tenant-a", "owner-1"),
        ("document-123", "tenant-b", "owner-1"),
        ("document-123", "tenant-a", "owner-2"),
    }
    client.close()


@pytest.mark.parametrize(
    ("document_id", "tenant_id", "owner_id", "invalid_field"),
    [
        ("", "tenant-a", "owner-1", "document_id"),
        ("document-123", "", "owner-1", "tenant_id"),
        ("document-123", "tenant-a", "", "owner_id"),
        ("document-123", "   ", "owner-1", "tenant_id"),
    ],
)
def test_qdrant_delete_requires_nonblank_document_tenant_and_owner_scope(
    document_id, tenant_id, owner_id, invalid_field
):
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "test_chunks", vector_size=2)

    with pytest.raises(ValueError, match=invalid_field):
        store.delete_by_document_id(
            document_id,
            tenant_id=tenant_id,
            owner_id=owner_id,
        )

    client.close()


def test_qdrant_payload_preserves_tenant_and_owner_provenance():
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client, "tenant_payload_test", vector_size=2)
    chunk = make_chunk().model_copy(
        update={"tenant_id": "tenant-a", "owner_id": "user-1"}
    )

    store.upsert([chunk], [[1.0, 0.0]])
    result = store.search([1.0, 0.0], limit=1)[0]

    assert result.payload["tenant_id"] == "tenant-a"
    assert result.payload["owner_id"] == "user-1"
    client.close()
