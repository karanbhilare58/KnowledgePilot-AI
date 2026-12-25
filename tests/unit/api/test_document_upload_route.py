from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.api.audit import AuditStoreUnavailableError, SQLiteUploadAuditStore
from backend.api.ingestion import DocumentIngestionResult
from backend.api.scope import TenantOwnerDocumentPolicy
from backend.api.security import AuthenticatedPrincipal, AuthenticationError
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse


class TokenVerifier:
    def verify(self, token: str) -> AuthenticatedPrincipal:
        if token == "writer":
            return AuthenticatedPrincipal(
                subject="owner-1",
                tenant_id="tenant-1",
                scopes=frozenset({"documents:write", "documents:read"}),
            )
        if token == "reader":
            return AuthenticatedPrincipal(
                subject="owner-2",
                tenant_id="tenant-1",
                scopes=frozenset({"documents:read"}),
            )
        raise AuthenticationError("invalid token")


class EmptyRetriever:
    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        return RetrievalResponse(query=request.query, result_count=0, results=[])


class FakeIngestionService:
    max_upload_bytes = 10

    def __init__(self, error: Exception | None = None) -> None:
        self.calls = []
        self.error = error

    def ingest(
        self, filename, content, principal, *, request_id=None
    ) -> DocumentIngestionResult:
        self.calls.append((filename, content, principal, request_id))
        if self.error is not None:
            raise self.error
        return DocumentIngestionResult(
            document_id="doc-1",
            filename=filename,
            file_type="txt",
            page_count=1,
            chunk_count=2,
        )


def make_client(
    *,
    rate_limit: int = 10,
    api_rate_limit: int = 300,
    audit_store=None,
    ingestion_error: Exception | None = None,
):
    ingestion = FakeIngestionService(error=ingestion_error)
    app = create_app(
        EmptyRetriever(),
        TokenVerifier(),
        TenantOwnerDocumentPolicy(),
        document_ingestion_service=ingestion,
        upload_rate_limit=rate_limit,
        upload_rate_window_seconds=60,
        api_rate_limit=api_rate_limit,
        api_rate_window_seconds=60,
        upload_audit_store=audit_store,
    )
    return TestClient(app), ingestion


def upload(client: TestClient, token: str = "writer", content: bytes = b"hello"):
    return client.post(
        "/v1/documents",
        content=content,
        headers={
            "Authorization": f"Bearer {token}",
            "X-Filename": "notes.txt",
            "Content-Type": "text/plain",
        },
    )


def test_upload_route_requires_documents_write_scope():
    client, ingestion = make_client()

    response = upload(client, token="reader")

    assert response.status_code == 403
    assert ingestion.calls == []


def test_upload_route_streams_body_to_ingestion_service_and_returns_summary():
    client, ingestion = make_client()

    response = upload(client)

    assert response.status_code == 201
    assert response.json() == {
        "document_id": "doc-1",
        "filename": "notes.txt",
        "file_type": "txt",
        "page_count": 1,
        "chunk_count": 2,
    }
    filename, content, principal, request_id = ingestion.calls[0]
    assert (filename, content) == ("notes.txt", b"hello")
    assert principal.tenant_id == "tenant-1"
    assert principal.subject == "owner-1"
    assert request_id == response.headers["X-Request-ID"]


def test_upload_route_returns_503_when_pii_alert_audit_storage_fails(tmp_path):
    audit_store = SQLiteUploadAuditStore(tmp_path / "audit.sqlite3")
    client, ingestion = make_client(
        audit_store=audit_store,
        ingestion_error=AuditStoreUnavailableError("audit write failed"),
    )

    response = upload(client)

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "PII alert audit storage is unavailable; document was not indexed"
    )
    assert len(ingestion.calls) == 1
    assert audit_store._connection.execute(
        "SELECT COUNT(*) FROM upload_audit_events"
    ).fetchone()[0] == 2  # attempted + failed outcome, no index event
    audit_store.close()


def test_upload_route_enforces_declared_and_streamed_size_limit():
    client, ingestion = make_client()

    response = upload(client, content=b"this body is too large")

    assert response.status_code == 413
    assert ingestion.calls == []


def test_upload_route_rejects_content_type_mismatch():
    client, ingestion = make_client()
    response = client.post(
        "/v1/documents",
        content=b"hello",
        headers={
            "Authorization": "Bearer writer",
            "X-Filename": "notes.txt",
            "Content-Type": "application/pdf",
        },
    )

    assert response.status_code == 415
    assert ingestion.calls == []


def test_upload_route_rejects_path_like_filename_before_reading_or_indexing():
    client, ingestion = make_client()
    response = client.post(
        "/v1/documents",
        content=b"hello",
        headers={
            "Authorization": "Bearer writer",
            "X-Filename": "../notes.txt",
            "Content-Type": "text/plain",
        },
    )

    assert response.status_code == 422
    assert ingestion.calls == []


def test_upload_route_applies_per_owner_rate_limit():
    client, ingestion = make_client(rate_limit=1)

    first = upload(client)
    second = upload(client)

    assert first.status_code == 201
    assert second.status_code == 429
    assert int(second.headers["Retry-After"]) > 0
    assert len(ingestion.calls) == 1


def test_authenticated_api_rate_limit_applies_before_endpoint_work():
    client, ingestion = make_client(api_rate_limit=1)

    first = upload(client)
    second = upload(client)

    assert first.status_code == 201
    assert second.status_code == 429
    assert "Retry-After" in second.headers
    assert len(ingestion.calls) == 1


def test_upload_route_persists_attempt_and_index_outcome(tmp_path):
    audit_store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    client, ingestion = make_client(audit_store=audit_store)

    response = upload(client)

    assert response.status_code == 201
    assert response.headers["X-Request-ID"]
    assert len(ingestion.calls) == 1
    with audit_store._connection as connection:
        rows = connection.execute(
            "SELECT event_type, request_id, tenant_id, owner_id, http_status, "
            "document_id, chunk_count FROM upload_audit_events ORDER BY sequence"
        ).fetchall()
    assert [row[0] for row in rows] == ["upload_attempted", "upload_indexed"]
    assert rows[0][1] == response.headers["X-Request-ID"]
    assert rows[1][1] == response.headers["X-Request-ID"]
    assert rows[1][2:] == ("tenant-1", "owner-1", 201, "doc-1", 2)
    audit_store.close()


def test_upload_rejection_is_recorded_with_http_status(tmp_path):
    audit_store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    client, ingestion = make_client(audit_store=audit_store)

    response = client.post(
        "/v1/documents",
        content=b"hello",
        headers={
            "Authorization": "Bearer writer",
            "X-Filename": "notes.txt",
            "Content-Type": "application/pdf",
        },
    )

    assert response.status_code == 415
    assert ingestion.calls == []
    event = audit_store._connection.execute(
        "SELECT event_type, http_status FROM upload_audit_events "
        "ORDER BY sequence DESC LIMIT 1"
    ).fetchone()
    assert event == ("upload_rejected", 415)
    audit_store.close()


def test_upload_audit_attempt_write_failure_blocks_ingestion():
    class FailingAuditStore:
        def append(self, event):
            raise OSError("audit volume unavailable")

    client, ingestion = make_client(audit_store=FailingAuditStore())

    response = upload(client)

    assert response.status_code == 503
    assert ingestion.calls == []