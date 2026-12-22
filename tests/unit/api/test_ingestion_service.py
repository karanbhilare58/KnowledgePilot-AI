import subprocess
from io import BytesIO

import pymupdf
from docx import Document as DocxDocument

from backend.api.ingestion import DocumentIngestionService
from backend.api.security import AuthenticatedPrincipal
from backend.ingestion.chunking.schema import Chunk
from backend.ingestion.chunking.tokenizer import RegexTokenizer


class FakeEncoder:
    tokenizer = RegexTokenizer()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(index + 1), 0.0, 1.0] for index, _ in enumerate(texts)]


class RecordingVectorStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def upsert(self, chunks, vectors) -> None:
        self.chunks = list(chunks)
        self.vectors = list(vectors)


def test_ingestion_binds_verified_tenant_and_owner_and_preserves_provenance():
    vector_store = RecordingVectorStore()
    service = DocumentIngestionService(FakeEncoder(), vector_store)
    principal = AuthenticatedPrincipal(
        subject="verified-owner",
        tenant_id="verified-tenant",
        scopes=frozenset({"documents:write"}),
    )

    result = service.ingest(
        "engineering-notes.txt",
        b"Redis eviction policy removes keys when memory pressure occurs.",
        principal,
    )

    assert result.filename == "engineering-notes.txt"
    assert result.file_type == "txt"
    assert result.page_count == 1
    assert result.chunk_count == len(vector_store.chunks) == len(vector_store.vectors)
    assert vector_store.chunks
    assert {chunk.tenant_id for chunk in vector_store.chunks} == {"verified-tenant"}
    assert {chunk.owner_id for chunk in vector_store.chunks} == {"verified-owner"}
    assert {chunk.document_id for chunk in vector_store.chunks} == {result.document_id}
    assert all("source" not in chunk.metadata for chunk in vector_store.chunks)
    assert all(chunk.filename == "engineering-notes.txt" for chunk in vector_store.chunks)


def test_ingestion_rejects_path_like_filename_before_writing_file():
    service = DocumentIngestionService(FakeEncoder(), RecordingVectorStore())
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    try:
        service.ingest("../secret.txt", b"content", principal)
    except ValueError as exc:
        assert "basename" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("Path-like filename should be rejected")


def test_ingestion_rejects_mismatched_file_signature():
    service = DocumentIngestionService(FakeEncoder(), RecordingVectorStore())
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    try:
        service.ingest("not-really.pdf", b"this is plain text", principal)
    except ValueError as exc:
        assert "PDF signature" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("Mismatched PDF signature should be rejected")


def test_ingestion_rejects_upload_size_before_parser_or_embedding():
    vector_store = RecordingVectorStore()
    service = DocumentIngestionService(
        FakeEncoder(), vector_store, max_upload_bytes=4
    )
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    try:
        service.ingest("notes.txt", b"12345", principal)
    except ValueError as exc:
        assert "4-byte limit" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("Oversized upload should be rejected")
    assert vector_store.chunks == []


def test_ingestion_parses_valid_pdf_and_indexes_page_provenance():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "PDF upload retains its page provenance.")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    vector_store = RecordingVectorStore()
    service = DocumentIngestionService(FakeEncoder(), vector_store)
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    result = service.ingest("guide.pdf", pdf_bytes, principal)

    assert result.file_type == "pdf"
    assert result.page_count == 1
    assert result.chunk_count == 1
    assert vector_store.chunks[0].page_number == 1
    assert vector_store.chunks[0].document_id == result.document_id


def test_ingestion_rejects_excessive_extracted_text_before_embedding():
    vector_store = RecordingVectorStore()
    service = DocumentIngestionService(
        FakeEncoder(), vector_store, max_extracted_characters=5
    )
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    try:
        service.ingest("notes.txt", b"abcdef", principal)
    except ValueError as exc:
        assert "character limit" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("Excessive extracted text should be rejected")
    assert vector_store.chunks == []


def test_ingestion_rejects_malformed_docx_container():
    service = DocumentIngestionService(FakeEncoder(), RecordingVectorStore())
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    try:
        service.ingest("malicious.docx", b"not-a-zip-file", principal)
    except ValueError as exc:
        assert "Office archive" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("Malformed DOCX should be rejected")


def test_ingestion_parses_valid_docx_and_indexes_its_content():
    document = DocxDocument()
    document.add_paragraph("A valid DOCX document contains searchable technical content.")
    buffer = BytesIO()
    document.save(buffer)
    vector_store = RecordingVectorStore()
    service = DocumentIngestionService(FakeEncoder(), vector_store)
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    result = service.ingest("design-notes.docx", buffer.getvalue(), principal)

    assert result.file_type == "docx"
    assert result.chunk_count == 1
    assert "searchable technical content" in vector_store.chunks[0].content


def test_pdf_page_limit_is_checked_before_text_extraction():
    pdf = pymupdf.open()
    for page_number in range(2):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Page number {page_number + 1}")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    vector_store = RecordingVectorStore()
    service = DocumentIngestionService(
        FakeEncoder(), vector_store, max_document_pages=1
    )
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    try:
        service.ingest("large.pdf", pdf_bytes, principal)
    except ValueError as exc:
        assert "1-page limit" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("PDF exceeding the page limit should be rejected")
    assert vector_store.chunks == []


def test_parser_timeout_fails_closed_without_embedding_or_indexing(monkeypatch):
    vector_store = RecordingVectorStore()
    service = DocumentIngestionService(
        FakeEncoder(), vector_store, parser_timeout_seconds=1
    )
    principal = AuthenticatedPrincipal(
        subject="owner", tenant_id="tenant", scopes=frozenset({"documents:write"})
    )

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], timeout=1)

    monkeypatch.setattr("backend.api.ingestion.subprocess.run", timeout)
    try:
        service.ingest("notes.txt", b"valid input", principal)
    except ValueError as exc:
        assert "time limit" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("A parser timeout must reject the upload")

    assert vector_store.chunks == []
    assert vector_store.vectors == []


def test_parser_worker_receives_no_provider_or_deployment_secrets(monkeypatch, tmp_path):
    captured = {}
    service = DocumentIngestionService(FakeEncoder(), RecordingVectorStore())
    source_path = tmp_path / "source.txt"
    output_path = tmp_path / "parsed.json"
    source_path.write_text("content", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "must-not-be-inherited")
    monkeypatch.setenv("QDRANT_API_KEY", "must-not-be-inherited")

    def fake_run(command, **kwargs):
        captured["environment"] = kwargs["env"]
        output_path.write_text("[]", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("backend.api.ingestion.subprocess.run", fake_run)

    assert service._parse_in_worker(source_path, output_path) == []
    assert "GROQ_API_KEY" not in captured["environment"]
    assert "QDRANT_API_KEY" not in captured["environment"]