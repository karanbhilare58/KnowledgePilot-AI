import pytest

from backend.ingestion.chunking import RegexTokenizer, chunk_document
from backend.ingestion.schema import Document


def test_chunking_applies_overlap_and_preserves_order():
    document = Document(
        filename="guide.txt",
        file_type="txt",
        content="alpha beta gamma delta epsilon",
    )

    chunks = chunk_document(document, chunk_size=3, chunk_overlap=1)

    assert [chunk.content for chunk in chunks] == [
        "alpha beta gamma",
        "gamma delta epsilon",
    ]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert [chunk.token_count for chunk in chunks] == [3, 3]


def test_chunking_preserves_source_provenance_and_offsets():
    document = Document(
        filename="manual.pdf",
        file_type="pdf",
        page_number=7,
        content="RAG uses retrieval before generation.",
        metadata={"source": "manual.pdf", "total_pages": 20},
    )

    chunks = chunk_document(document, chunk_size=3, chunk_overlap=0)

    first = chunks[0]
    assert first.document_id == document.document_id
    assert first.filename == "manual.pdf"
    assert first.file_type == "pdf"
    assert first.page_number == 7
    assert first.metadata == document.metadata
    assert document.content[first.start_char:first.end_char] == first.content


def test_chunking_preserves_trusted_tenant_and_owner_metadata():
    document = Document(
        filename="private-guide.pdf",
        file_type="pdf",
        content="Tenant scoped documents preserve owner identity.",
        tenant_id="tenant-a",
        owner_id="user-123",
    )

    chunks = chunk_document(document, chunk_size=20, chunk_overlap=0)

    assert chunks
    assert all(chunk.tenant_id == "tenant-a" for chunk in chunks)
    assert all(chunk.owner_id == "user-123" for chunk in chunks)


def test_chunk_ids_are_deterministic_for_same_document_and_settings():
    document = Document(
        filename="notes.txt",
        file_type="txt",
        content="one two three four five",
    )

    first_run = chunk_document(document, chunk_size=2, chunk_overlap=0)
    second_run = chunk_document(document, chunk_size=2, chunk_overlap=0)

    assert [chunk.chunk_id for chunk in first_run] == [
        chunk.chunk_id for chunk in second_run
    ]


def test_empty_document_returns_no_chunks():
    document = Document(filename="empty.txt", file_type="txt", content=" \n ")

    assert chunk_document(document) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (10, -1), (10, 10), (5, 6)],
)
def test_invalid_chunk_configuration_raises(chunk_size, chunk_overlap):
    document = Document(
        filename="notes.txt",
        file_type="txt",
        content="some text",
    )

    with pytest.raises(ValueError):
        chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_default_tokenizer_is_identified_in_chunk_metadata():
    document = Document(
        filename="notes.txt",
        file_type="txt",
        content="RAG, embeddings, and retrieval.",
    )

    chunks = chunk_document(document, chunk_size=20, chunk_overlap=0)

    assert chunks[0].tokenizer == RegexTokenizer.name
    assert chunks[0].token_count == 7