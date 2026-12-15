from backend.ingestion.normalization import normalize_document, normalize_text
from backend.ingestion.schema import Document


def test_normalize_unicode_line_endings_and_null_characters():
    text = "  Cafe\u0301\r\n\r\n\r\nValue\x00= 42\r"

    result = normalize_text(text)

    assert result == "  Café\n\nValue= 42"


def test_normalization_preserves_case_punctuation_and_indentation():
    text = "API_KEY = 'AbC-123'\n    return value != None"

    result = normalize_text(text)

    assert result == text


def test_normalize_document_returns_copy_and_preserves_provenance():
    source = Document(
        filename="guide.pdf",
        file_type="pdf",
        page_number=3,
        content="\n\nRAG\r\n\n",
        tenant_id="tenant-a",
        owner_id="user-1",
        metadata={"source": "manual.pdf", "section": "retrieval"},
    )

    result = normalize_document(source)

    assert result.content == "RAG"
    assert source.content == "\n\nRAG\r\n\n"
    assert result.document_id == source.document_id
    assert result.filename == source.filename
    assert result.page_number == source.page_number
    assert result.tenant_id == source.tenant_id
    assert result.owner_id == source.owner_id
    assert result.metadata == source.metadata