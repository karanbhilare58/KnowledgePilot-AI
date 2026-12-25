import subprocess
from io import BytesIO
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

from backend.api import ingestion as ingestion_module
from backend.api.audit import SQLiteUploadAuditStore
from backend.api.ingestion import DocumentIngestionService
from backend.api.security import AuthenticatedPrincipal
from backend.ingestion.chunking.schema import Chunk
from backend.ingestion.chunking.tokenizer import RegexTokenizer
from backend.security.pii_dlp import (
    PiiDetectionReport,
    PiiFinding,
    PiiRedactionResult,
)
from backend.security.pii_policy import PiiPolicyConfig, PiiPolicyEngine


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


class FakePiiProvider:
    def analyze(self, text: str, *, surface="standalone"):
        value = "contact@example.com"
        present = value in text
        findings = (
            [PiiFinding(entity_type="EMAIL_ADDRESS", start=text.index(value), end=text.index(value) + len(value), score=0.99)]
            if present
            else []
        )
        return PiiDetectionReport(
            surface=surface,
            entity_count=len(findings),
            entity_types=["EMAIL_ADDRESS"] if findings else [],
            findings=findings,
        )

    def redact(self, text: str, *, surface="standalone"):
        report = self.analyze(text, surface=surface)
        redacted_text = text.replace("contact@example.com", "[EMAIL_ADDRESS]")
        return PiiRedactionResult(
            redacted_text=redacted_text,
            detection=report,
            redacted=report.entity_count > 0,
        )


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


def test_ingestion_redacts_pii_before_embedding_and_indexing():
    vector_store = RecordingVectorStore()
    policy = PiiPolicyEngine(
        FakePiiProvider(),
        PiiPolicyConfig(surface_actions={"document_ingestion": "redact"}),
    )
    service = DocumentIngestionService(
        FakeEncoder(), vector_store, pii_policy_engine=policy
    )
    principal = AuthenticatedPrincipal(
        subject="verified-owner",
        tenant_id="verified-tenant",
        scopes=frozenset({"documents:write"}),
    )

    service.ingest(
        "contact-notes.txt",
        b"Contact contact@example.com for the API deployment notes.",
        principal,
    )

    assert vector_store.chunks
    assert all("contact@example.com" not in chunk.content for chunk in vector_store.chunks)
    assert all("[EMAIL_ADDRESS]" in chunk.content for chunk in vector_store.chunks)
    assert all(chunk.metadata["pii_redacted"] is True for chunk in vector_store.chunks)


def test_ingestion_redacts_pii_from_filename_before_citation_and_indexing():
    vector_store = RecordingVectorStore()
    policy = PiiPolicyEngine(
        FakePiiProvider(),
        PiiPolicyConfig(surface_actions={"document_ingestion": "redact"}),
    )
    service = DocumentIngestionService(
        FakeEncoder(), vector_store, pii_policy_engine=policy
    )
    principal = AuthenticatedPrincipal(
        subject="verified-owner",
        tenant_id="verified-tenant",
        scopes=frozenset({"documents:write"}),
    )

    result = service.ingest(
        "contact@example.com.txt",
        b"Technical deployment notes without personal details.",
        principal,
        request_id="request-ingest-1",
    )

    assert result.filename == "[EMAIL_ADDRESS].txt"
    assert all(chunk.filename == "[EMAIL_ADDRESS].txt" for chunk in vector_store.chunks)
    assert all("contact@example.com" not in chunk.filename for chunk in vector_store.chunks)


def test_ingestion_alert_action_marks_chunks_and_audits_before_indexing(tmp_path):
    vector_store = RecordingVectorStore()
    audit_store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    policy = PiiPolicyEngine(
        FakePiiProvider(),
        PiiPolicyConfig(surface_actions={"document_ingestion": "alert"}),
    )
    service = DocumentIngestionService(
        FakeEncoder(),
        vector_store,
        pii_policy_engine=policy,
        pii_alert_audit_store=audit_store,
    )
    principal = AuthenticatedPrincipal(
        subject="verified-owner",
        tenant_id="verified-tenant",
        scopes=frozenset({"documents:write"}),
    )

    result = service.ingest(
        "contact@example.com.txt",
        b"Technical deployment notes without personal details.",
        principal,
        request_id="request-ingest-1",
    )

    assert result.filename == "contact@example.com.txt"
    assert vector_store.chunks
    assert all(chunk.metadata["pii_alert"] is True for chunk in vector_store.chunks)
    assert all("EMAIL_ADDRESS" in chunk.metadata["pii_entity_types"] for chunk in vector_store.chunks)
    assert result.pii_alert_count == 1
    event = audit_store._connection.execute(
        "SELECT request_id, surface, resource_id, alert_count, entity_count, "
        "entity_types_json FROM pii_security_audit_events"
    ).fetchone()
    assert event == (
        "request-ingest-1",
        "document_ingestion",
        result.document_id,
        1,
        1,
        '["EMAIL_ADDRESS"]',
    )
    audit_store.close()


def test_ingestion_alert_fails_closed_without_audit_sink():
    vector_store = RecordingVectorStore()
    policy = PiiPolicyEngine(
        FakePiiProvider(),
        PiiPolicyConfig(surface_actions={"document_ingestion": "alert"}),
    )
    service = DocumentIngestionService(
        FakeEncoder(), vector_store, pii_policy_engine=policy
    )
    principal = AuthenticatedPrincipal(
        subject="verified-owner",
        tenant_id="verified-tenant",
        scopes=frozenset({"documents:write"}),
    )

    try:
        service.ingest(
            "contact@example.com.txt",
            b"Technical deployment notes without personal details.",
            principal,
        )
    except RuntimeError as exc:
        assert "audit storage is unavailable" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("An alert without an audit sink must not be indexed")

    assert vector_store.chunks == []
    assert vector_store.vectors == []


def test_ingestion_blocks_pii_before_any_embedding_or_index_write():
    vector_store = RecordingVectorStore()
    policy = PiiPolicyEngine(
        FakePiiProvider(),
        PiiPolicyConfig(surface_actions={"document_ingestion": "block"}),
    )
    service = DocumentIngestionService(
        FakeEncoder(), vector_store, pii_policy_engine=policy
    )
    principal = AuthenticatedPrincipal(
        subject="verified-owner",
        tenant_id="verified-tenant",
        scopes=frozenset({"documents:write"}),
    )

    try:
        service.ingest(
            "contact-notes.txt",
            b"Contact contact@example.com for the API deployment notes.",
            principal,
        )
    except ValueError as exc:
        assert "personal-data policy" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("PII-blocked documents must not be indexed")

    assert vector_store.chunks == []
    assert vector_store.vectors == []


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
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    source_path = input_dir / "source.txt"
    output_path = output_dir / "parsed.json"
    source_path.write_text("content", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "must-not-be-inherited")
    monkeypatch.setenv("QDRANT_API_KEY", "must-not-be-inherited")

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["environment"] = kwargs["env"]
        output_path.write_text("[]", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("backend.api.ingestion.subprocess.run", fake_run)

    assert service._parse_in_worker(source_path, output_path) == []
    assert captured["environment"] == {}
    assert "GROQ_API_KEY" not in captured["environment"]
    assert "QDRANT_API_KEY" not in captured["environment"]
    command = captured["command"]
    assert "--unshare-all" in command
    assert "--unshare-user" in command
    assert "--disable-userns" in command
    assert "--cap-drop" in command and command[command.index("--cap-drop") + 1] == "ALL"
    assert command[command.index("--uid") + 1] == "65534"
    assert command[command.index("--gid") + 1] == "65534"
    assert "--ro-bind" in command
    assert "--bind" in command
    project_root = Path(ingestion_module.__file__).resolve().parents[2]
    readonly_sources = [
        command[index + 1]
        for index, value in enumerate(command[:-2])
        if value == "--ro-bind"
    ]
    assert str(project_root) not in readonly_sources
    assert ".env" not in command


def test_parser_fails_closed_when_bubblewrap_is_missing(monkeypatch, tmp_path):
    service = DocumentIngestionService(FakeEncoder(), RecordingVectorStore())
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    source_path = input_dir / "source.txt"
    output_path = output_dir / "parsed.json"
    source_path.write_text("content", encoding="utf-8")
    monkeypatch.setattr("backend.api.ingestion.shutil.which", lambda _: None)

    try:
        service._parse_in_worker(source_path, output_path)
    except ValueError as exc:
        assert "requires Bubblewrap" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("Uploads must fail closed when the sandbox is missing")