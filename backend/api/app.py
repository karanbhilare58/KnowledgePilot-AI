"""FastAPI application factory with mandatory authentication and tenant scoping."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from hashlib import sha256
from threading import Lock
from typing import Protocol
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from backend.api.audit import (
    AuditStoreUnavailableError,
    PiiSecurityAuditEvent,
    UploadAuditEvent,
    UploadAuditStore,
)
from backend.api.ingestion import DocumentIngestionResult
from backend.api.scope import (
    AuthorizationError,
    DocumentAuthorizationPolicy,
)
from backend.api.security import (
    AuthenticatedPrincipal,
    AuthenticationError,
    AuthenticationServiceUnavailable,
)
from backend.conversations import (
    ConversationConflictError,
    ConversationDetail,
    ConversationLimitError,
    ConversationMessage,
    ConversationNotFoundError,
    ConversationSummary,
    IdempotencyConflictError,
    IdempotencyInProgressError,
    IdempotencyReservationLostError,
    IdempotentConversationTurn,
    build_conversation_retrieval_query,
)
from backend.conversations.sqlite_store import ConversationStore
from backend.generation.citations import render_markdown_answer
from backend.generation.schema import GeneratedAnswer
from backend.generation.service import AnswerGenerationResponse
from backend.retrieval.evidence_gate import EvidenceGateDecision
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse

logger = logging.getLogger(__name__)


class TokenVerifier(Protocol):
    """Authenticate a raw bearer token and return trusted principal claims."""

    def verify(self, token: str) -> AuthenticatedPrincipal:
        """Verify the token's signature and claims."""


class RetrievalService(Protocol):
    """Search interface accepted by the API factory."""

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Retrieve evidence using the supplied server-derived scope."""


class AnswerService(Protocol):
    """Conversation-aware interface to the grounded answer-generation service."""

    def answer(
        self,
        request: RetrievalRequest,
        *,
        conversation_history: list[ConversationMessage],
        current_question: str,
    ) -> AnswerGenerationResponse:
        """Generate and verify an answer using evidence and untrusted history."""


class DocumentIngestionService(Protocol):
    """Authenticated upload and indexing boundary."""

    max_upload_bytes: int

    def ingest(
        self,
        filename: str,
        content: bytes,
        principal: AuthenticatedPrincipal,
        *,
        request_id: str | None = None,
    ) -> DocumentIngestionResult:
        """Validate and index one tenant-owned document."""


class _SlidingWindowRateLimiter:
    """Small process-local limiter for expensive authenticated upload work."""

    def __init__(self, limit: int, window_seconds: int) -> None:
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("Upload rate limit and window must be positive")
        self.limit = limit
        self.window_seconds = window_seconds
        self._events: dict[tuple[str, str], deque[float]] = {}
        self._lock = Lock()

    def check(self, key: tuple[str, str]) -> int | None:
        now = time.monotonic()
        with self._lock:
            events = self._events.setdefault(key, deque())
            cutoff = now - self.window_seconds
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                return max(1, int(events[0] + self.window_seconds - now + 0.999))
            events.append(now)
            if len(self._events) > 10_000:
                stale_keys = [
                    event_key
                    for event_key, timestamps in self._events.items()
                    if not timestamps or timestamps[-1] <= cutoff
                ]
                for event_key in stale_keys:
                    self._events.pop(event_key, None)
            return None


class SearchRequest(BaseModel):
    """Public search body; identity and document scope are deliberately absent."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=50)
    file_types: list[str] | None = Field(default=None, max_length=20)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query cannot contain only whitespace")
        return normalized

    @field_validator("file_types")
    @classmethod
    def normalize_file_types(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        normalized = [value.strip().lower().lstrip(".") for value in values]
        if any(not value for value in normalized):
            raise ValueError("file_types cannot contain empty values")
        return list(dict.fromkeys(normalized))


class ConversationCreateRequest(BaseModel):
    """Client-controlled conversation display title; ownership is server-side."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="New conversation", min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("title cannot contain only whitespace")
        return normalized


class ConversationTurnRequest(BaseModel):
    """One current user question; conversation identity comes from path/JWT."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=50)
    file_types: list[str] | None = Field(default=None, max_length=20)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question cannot contain only whitespace")
        return normalized

    @field_validator("file_types")
    @classmethod
    def normalize_file_types(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        normalized = [value.strip().lower().lstrip(".") for value in values]
        if any(not value for value in normalized):
            raise ValueError("file_types cannot contain empty values")
        return list(dict.fromkeys(normalized))


class ConversationTurnResponse(BaseModel):
    """A completed turn with the persisted user/assistant pair."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: str
    user_message: ConversationMessage
    assistant_message: ConversationMessage
    answer: GeneratedAnswer
    answer_markdown: str
    evidence_decision: EvidenceGateDecision
    history_truncated: bool
    provider: str | None = None
    model: str | None = None
    idempotency_replayed: bool = False


class PiiAuditDeliveryStatus(BaseModel):
    """Aggregate outbox state for explicitly authorized security operators."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    forwarding_configured: bool
    total: int = Field(ge=0)
    delivered: int = Field(ge=0)
    dead_lettered: int = Field(ge=0)
    pending: int = Field(ge=0)
    leased: int = Field(ge=0)
    oldest_pending_age_seconds: int = Field(ge=0)
    oldest_dead_letter_age_seconds: int = Field(ge=0)
    seconds_since_last_successful_delivery: int | None = Field(default=None, ge=0)
    retry_ready: int = Field(ge=0)
    expired_leases: int = Field(ge=0)


def _sse_event(event: str, payload: dict[str, object]) -> str:
    """Serialize one server-sent event with compact JSON data."""

    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def _validated_idempotency_key(value: str | None) -> str | None:
    # Direct endpoint invocation is used by the generator-disconnect tests;
    # FastAPI's Header sentinel must behave like its documented None default.
    if value is None or not isinstance(value, str):
        return None
    if (
        not value
        or len(value) > 128
        or any(ord(character) < 33 or ord(character) > 126 for character in value)
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Idempotency-Key must contain 1..128 visible ASCII characters",
        )
    return value


def _conversation_turn_request_hash(body: ConversationTurnRequest) -> str:
    normalized = json.dumps(
        {
            "question": body.question,
            "top_k": body.top_k,
            "file_types": sorted(body.file_types) if body.file_types else None,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(normalized.encode("utf-8")).hexdigest()


def _turn_response_metadata(
    generation: AnswerGenerationResponse,
    answer_markdown: str,
    history_truncated: bool,
) -> dict[str, object]:
    return {
        "answer": generation.answer.model_dump(mode="json"),
        "answer_markdown": answer_markdown,
        "evidence_decision": generation.evidence_decision.model_dump(mode="json"),
        "history_truncated": history_truncated,
        "provider": generation.provider,
        "model": generation.model,
    }


def _append_pii_alert_events(
    *,
    audit_store: UploadAuditStore | None,
    request_id: str,
    principal: AuthenticatedPrincipal,
    reports: list,
    resource_type: str,
    resource_id: str,
) -> None:
    """Persist alert decisions using metadata only; fail closed on sink errors."""

    grouped: dict[str, dict[str, object]] = {}
    for report in reports:
        if not getattr(report, "pii_alert", False):
            continue
        entity_count = int(getattr(report, "pii_entity_count", 0))
        entity_types = getattr(report, "pii_entity_types", [])
        if entity_count < 1 or not entity_types:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PII alert metadata is incomplete; request was not persisted",
            )
        surface = report.surface
        current = grouped.setdefault(
            surface,
            {"alert_count": 0, "entity_count": 0, "entity_types": set()},
        )
        current["alert_count"] = int(current["alert_count"]) + 1
        current["entity_count"] = int(current["entity_count"]) + entity_count
        current_types = current["entity_types"]
        if isinstance(current_types, set):
            current_types.update(entity_types)

    if not grouped:
        return
    if audit_store is None or not callable(getattr(audit_store, "append_pii_alert", None)):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PII alert audit storage is unavailable; request was not persisted",
        )

    for surface, values in grouped.items():
        entity_types = values["entity_types"]
        try:
            audit_store.append_pii_alert(
                PiiSecurityAuditEvent(
                    request_id=request_id,
                    tenant_id=principal.tenant_id,
                    owner_id=principal.subject,
                    surface=surface,
                    resource_type=resource_type,
                    resource_id=resource_id,
                    alert_count=int(values["alert_count"]),
                    entity_count=int(values["entity_count"]),
                    entity_types=sorted(entity_types) if isinstance(entity_types, set) else [],
                )
            )
        except Exception as exc:
            logger.exception(
                "pii_security_audit_write_failed",
                extra={
                    "request_id": request_id,
                    "tenant_id": principal.tenant_id,
                    "owner_id": principal.subject,
                    "surface": surface,
                },
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PII alert audit storage is unavailable; request was not persisted",
            ) from exc


def _response_from_idempotent_turn(
    conversation_id: str,
    record: IdempotentConversationTurn,
) -> ConversationTurnResponse:
    metadata = record.response_metadata
    try:
        return ConversationTurnResponse(
            conversation_id=conversation_id,
            user_message=record.user_message,
            assistant_message=record.assistant_message,
            answer=GeneratedAnswer.model_validate(metadata["answer"], strict=True),
            answer_markdown=metadata["answer_markdown"],
            evidence_decision=EvidenceGateDecision.model_validate(
                metadata["evidence_decision"], strict=True
            ),
            history_truncated=metadata["history_truncated"],
            provider=metadata.get("provider"),
            model=metadata.get("model"),
            idempotency_replayed=record.replayed,
        )
    except (KeyError, TypeError, ValidationError) as exc:
        raise RuntimeError("Stored idempotent response could not be reconstructed") from exc


def _build_retrieval_query(
    retriever: RetrievalService,
    current_question: str,
    history: list[ConversationMessage],
) -> str:
    """Build bounded history context using the active embedding tokenizer when available."""

    max_query_tokens = getattr(retriever, "max_query_tokens", None)
    if max_query_tokens is None:
        return build_conversation_retrieval_query(current_question, history)
    if (
        isinstance(max_query_tokens, bool)
        or not isinstance(max_query_tokens, int)
        or max_query_tokens <= 0
    ):
        raise RuntimeError("Retriever exposes an invalid max_query_tokens value")
    token_counter = getattr(retriever, "count_query_tokens", None)
    if not callable(token_counter):
        raise TypeError(
            "Retriever exposes max_query_tokens without a query-token counter"
        )
    return build_conversation_retrieval_query(
        current_question,
        history,
        max_query_tokens=max_query_tokens,
        token_counter=token_counter,
    )


def create_app(
    retriever: RetrievalService,
    token_verifier: TokenVerifier,
    authorization_policy: DocumentAuthorizationPolicy,
    conversation_store: ConversationStore | None = None,
    answer_service: AnswerService | None = None,
    document_ingestion_service: DocumentIngestionService | None = None,
    upload_rate_limit: int = 10,
    upload_rate_window_seconds: int = 3_600,
    api_rate_limit: int = 300,
    api_rate_window_seconds: int = 60,
    upload_audit_store: UploadAuditStore | None = None,
    pii_audit_forwarding_enabled: bool = False,
) -> FastAPI:
    """Create a secured API; no default/anonymous authenticator is provided."""

    app = FastAPI(
        title="KnowledgePilot API",
        version="0.1.0",
        description=(
            "Tenant-scoped technical-document retrieval. Bearer tokens must be "
            "issued by the configured identity provider."
        ),
    )

    @app.middleware("http")
    async def add_api_security_headers(request: Request, call_next):
        """Apply baseline browser/cache protections to every API response."""

        request_id = str(uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-ID"] = request_id

        if request.method == "POST" and request.url.path == "/v1/documents":
            principal = getattr(request.state, "authenticated_principal", None)
            audit_store = app.state.upload_audit_store
            if principal is not None and audit_store is not None:
                details = getattr(request.state, "upload_audit_details", {})
                if response.status_code == status.HTTP_201_CREATED:
                    event_type = "upload_indexed"
                elif response.status_code >= 500:
                    event_type = "upload_failed"
                else:
                    event_type = "upload_rejected"
                try:
                    audit_store.append(
                        UploadAuditEvent(
                            event_type=event_type,
                            request_id=request_id,
                            tenant_id=principal.tenant_id,
                            owner_id=principal.subject,
                            file_type=details.get("file_type"),
                            http_status=response.status_code,
                            document_id=details.get("document_id"),
                            chunk_count=details.get("chunk_count"),
                        )
                    )
                except Exception:
                    # The attempted event was committed before endpoint work.
                    # Keep the outcome failure visible to operational logging.
                    logger.exception(
                        "document_upload_audit_outcome_write_failed",
                        extra={
                            "tenant_id": principal.tenant_id,
                            "owner_id": principal.subject,
                            "request_id": request_id,
                        },
                    )
        return response

    app.state.conversation_store = conversation_store
    app.state.answer_service = answer_service
    app.state.document_ingestion_service = document_ingestion_service
    app.state.upload_audit_store = upload_audit_store
    app.state.pii_audit_forwarding_enabled = pii_audit_forwarding_enabled
    upload_limiter = _SlidingWindowRateLimiter(
        upload_rate_limit, upload_rate_window_seconds
    )
    api_limiter = _SlidingWindowRateLimiter(api_rate_limit, api_rate_window_seconds)
    bearer_scheme = HTTPBearer(auto_error=False, bearerFormat="JWT")

    def get_principal(
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = Depends(  # noqa: B008
            bearer_scheme
        ),
    ) -> AuthenticatedPrincipal:
        if credentials is None or credentials.scheme.casefold() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Bearer authentication is required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            principal = token_verifier.verify(credentials.credentials)
            request.state.authenticated_principal = principal
            if request.method == "POST" and request.url.path == "/v1/documents":
                audit_store = app.state.upload_audit_store
                if audit_store is not None:
                    try:
                        audit_store.append(
                            UploadAuditEvent(
                                event_type="upload_attempted",
                                request_id=request.state.request_id,
                                tenant_id=principal.tenant_id,
                                owner_id=principal.subject,
                            )
                        )
                    except Exception as exc:
                        logger.exception(
                            "document_upload_audit_attempt_write_failed",
                            extra={
                                "tenant_id": principal.tenant_id,
                                "owner_id": principal.subject,
                                "request_id": request.state.request_id,
                            },
                        )
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Upload audit storage is unavailable",
                        ) from exc
            retry_after = api_limiter.check((principal.tenant_id, principal.subject))
            if retry_after is not None:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Authenticated API rate limit exceeded",
                    headers={"Retry-After": str(retry_after)},
                )
            return principal
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Bearer token is invalid",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except AuthenticationServiceUnavailable as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication service is unavailable",
            ) from exc

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get(
        "/v1/admin/security-audit/delivery",
        response_model=PiiAuditDeliveryStatus,
        tags=["security-audit"],
        summary="Read aggregate PII audit delivery counters",
    )
    def pii_audit_delivery_status(
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
    ) -> PiiAuditDeliveryStatus:
        """Expose aggregate delivery health only to security-audit operators."""

        if "security:audit:read" not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to read security audit status",
            )
        audit_store = app.state.upload_audit_store
        stats_reader = getattr(audit_store, "pii_audit_delivery_stats", None)
        if not callable(stats_reader):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PII audit delivery status is unavailable",
            )
        try:
            stats = stats_reader()
            return PiiAuditDeliveryStatus(
                forwarding_configured=app.state.pii_audit_forwarding_enabled,
                **stats,
            )
        except Exception as exc:
            logger.exception(
                "pii_audit_delivery_status_read_failed",
                extra={"operator_subject": principal.subject},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PII audit delivery status is unavailable",
            ) from exc

    @app.get(
        "/metrics/security-audit",
        response_class=PlainTextResponse,
        tags=["security-audit"],
        summary="Scrape aggregate PII audit delivery metrics",
    )
    def pii_audit_delivery_metrics(
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
    ) -> PlainTextResponse:
        """Expose low-cardinality Prometheus metrics to audit operators."""

        snapshot = pii_audit_delivery_status(principal)
        samples = [
            (
                "knowledgepilot_pii_audit_forwarding_configured",
                int(snapshot.forwarding_configured),
            ),
            ("knowledgepilot_pii_audit_outbox_rows", snapshot.total),
            (
                'knowledgepilot_pii_audit_outbox_events{state="delivered"}',
                snapshot.delivered,
            ),
            (
                'knowledgepilot_pii_audit_outbox_events{state="dead_lettered"}',
                snapshot.dead_lettered,
            ),
            (
                'knowledgepilot_pii_audit_outbox_events{state="pending"}',
                snapshot.pending,
            ),
            (
                'knowledgepilot_pii_audit_outbox_events{state="leased"}',
                snapshot.leased,
            ),
            ("knowledgepilot_pii_audit_retry_ready_events", snapshot.retry_ready),
            ("knowledgepilot_pii_audit_expired_leases", snapshot.expired_leases),
            (
                "knowledgepilot_pii_audit_oldest_pending_age_seconds",
                snapshot.oldest_pending_age_seconds,
            ),
            (
                "knowledgepilot_pii_audit_oldest_dead_letter_age_seconds",
                snapshot.oldest_dead_letter_age_seconds,
            ),
            (
                "knowledgepilot_pii_audit_seconds_since_last_successful_delivery",
                (
                    snapshot.seconds_since_last_successful_delivery
                    if snapshot.seconds_since_last_successful_delivery is not None
                    else -1
                ),
            ),
        ]
        lines = [
            "# HELP knowledgepilot_pii_audit_forwarding_configured Whether a SIEM endpoint is configured (1) or not (0).",
            "# TYPE knowledgepilot_pii_audit_forwarding_configured gauge",
            "# HELP knowledgepilot_pii_audit_outbox_rows Total rows retained in the PII audit outbox.",
            "# TYPE knowledgepilot_pii_audit_outbox_rows gauge",
            "# HELP knowledgepilot_pii_audit_outbox_events Events in each PII audit outbox state.",
            "# TYPE knowledgepilot_pii_audit_outbox_events gauge",
            "# HELP knowledgepilot_pii_audit_retry_ready_events Pending events currently eligible for another delivery attempt.",
            "# TYPE knowledgepilot_pii_audit_retry_ready_events gauge",
            "# HELP knowledgepilot_pii_audit_expired_leases Pending events whose lease has expired.",
            "# TYPE knowledgepilot_pii_audit_expired_leases gauge",
            "# HELP knowledgepilot_pii_audit_oldest_pending_age_seconds Age of the oldest pending event; zero when none exist.",
            "# TYPE knowledgepilot_pii_audit_oldest_pending_age_seconds gauge",
            "# HELP knowledgepilot_pii_audit_oldest_dead_letter_age_seconds Age of the oldest dead-letter event; zero when none exist.",
            "# TYPE knowledgepilot_pii_audit_oldest_dead_letter_age_seconds gauge",
            "# HELP knowledgepilot_pii_audit_seconds_since_last_successful_delivery Seconds since last 2xx acknowledgement; -1 means none recorded.",
            "# TYPE knowledgepilot_pii_audit_seconds_since_last_successful_delivery gauge",
        ]
        lines.extend(f"{name} {value}" for name, value in samples)
        return PlainTextResponse(
            content="\n".join(lines) + "\n",
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post(
        "/v1/search",
        response_model=RetrievalResponse,
        tags=["retrieval"],
    )
    def search(
        body: SearchRequest,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
    ) -> RetrievalResponse:
        try:
            scope = authorization_policy.authorize(principal)
        except AuthorizationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to search documents",
            ) from exc

        try:
            retrieval_query = _build_retrieval_query(retriever, body.query, [])
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        retrieval_request = RetrievalRequest(
            query=retrieval_query,
            top_k=body.top_k,
            file_types=body.file_types,
            tenant_id=scope.tenant_id,
            owner_id=scope.owner_id,
            document_ids=scope.document_ids,
        )
        return retriever.retrieve(retrieval_request)

    @app.post(
        "/v1/documents",
        response_model=DocumentIngestionResult,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        summary="Upload and index one tenant-owned technical document",
    )
    async def upload_document(
        request: Request,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
        filename: str = Header(alias="X-Filename"),
    ) -> DocumentIngestionResult:
        """Accept a bounded raw file body; ownership is taken only from JWT claims."""

        if "documents:write" not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to upload documents",
            )
        ingestion_service = app.state.document_ingestion_service
        if ingestion_service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Document ingestion is not configured",
            )

        if (
            not filename
            or len(filename) > 255
            or "/" in filename
            or "\\" in filename
            or any(ord(character) < 32 or ord(character) == 127 for character in filename)
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="X-Filename must be a plain basename without control characters",
            )

        suffix = filename.rsplit(".", 1)[-1].casefold() if "." in filename else ""
        allowed_types = {
            "pdf": {"application/pdf", "application/octet-stream"},
            "docx": {
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "application/octet-stream",
            },
            "txt": {"text/plain", "application/octet-stream"},
            "html": {"text/html", "application/xhtml+xml", "application/octet-stream"},
            "htm": {"text/html", "application/xhtml+xml", "application/octet-stream"},
        }
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type not in allowed_types.get(suffix, set()):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Content-Type does not match a supported document format",
            )

        max_upload_bytes = ingestion_service.max_upload_bytes
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Content-Length must be a valid integer",
                ) from exc
            if declared_length < 0 or declared_length > max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Upload exceeds the {max_upload_bytes}-byte limit",
                )

        retry_after = upload_limiter.check((principal.tenant_id, principal.subject))
        if retry_after is not None:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Document upload rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )

        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Upload exceeds the {max_upload_bytes}-byte limit",
                )
            body.extend(part)

        try:
            result = ingestion_service.ingest(
                filename,
                bytes(body),
                principal,
                request_id=request.state.request_id,
            )
        except AuditStoreUnavailableError as exc:
            logger.exception(
                "pii_alert_audit_unavailable",
                extra={"tenant_id": principal.tenant_id, "owner_id": principal.subject},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PII alert audit storage is unavailable; document was not indexed",
            ) from exc
        except (ValueError, OSError) as exc:
            logger.warning(
                "document_upload_rejected",
                extra={"tenant_id": principal.tenant_id, "owner_id": principal.subject},
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception(
                "document_upload_failed",
                extra={"tenant_id": principal.tenant_id, "owner_id": principal.subject},
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Document ingestion failed; the document was not confirmed indexed",
            ) from exc

        logger.info(
            "document_upload_indexed",
            extra={
                "tenant_id": principal.tenant_id,
                "owner_id": principal.subject,
                "document_id": result.document_id,
                "chunk_count": result.chunk_count,
                "file_type": result.file_type,
            },
        )
        request.state.upload_audit_details = {
            "file_type": result.file_type,
            "document_id": result.document_id,
            "chunk_count": result.chunk_count,
        }
        return result

    def get_conversation_store() -> ConversationStore:
        if app.state.conversation_store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Conversation memory is not configured",
            )
        return app.state.conversation_store

    def get_answer_service() -> AnswerService:
        if app.state.answer_service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Answer generation is not configured",
            )
        return app.state.answer_service

    def get_optional_answer_service() -> AnswerService | None:
        return app.state.answer_service

    @app.post(
        "/v1/conversations",
        response_model=ConversationSummary,
        status_code=status.HTTP_201_CREATED,
        tags=["conversations"],
    )
    def create_conversation(
        body: ConversationCreateRequest,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
        store: ConversationStore = Depends(get_conversation_store),  # noqa: B008
    ) -> ConversationSummary:
        if "conversations:write" not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to create conversations",
            )
        try:
            return store.create_conversation(
                tenant_id=principal.tenant_id,
                owner_id=principal.subject,
                title=body.title,
            )
        except ConversationLimitError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

    @app.get(
        "/v1/conversations",
        response_model=list[ConversationSummary],
        tags=["conversations"],
    )
    def list_conversations(
        limit: int = 20,
        offset: int = 0,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
        store: ConversationStore = Depends(get_conversation_store),  # noqa: B008
    ) -> list[ConversationSummary]:
        if "conversations:read" not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to read conversations",
            )
        if not 1 <= limit <= 100 or offset < 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="limit must be 1..100 and offset cannot be negative",
            )
        return store.list_conversations(
            tenant_id=principal.tenant_id,
            owner_id=principal.subject,
            limit=limit,
            offset=offset,
        )

    @app.get(
        "/v1/conversations/{conversation_id}",
        response_model=ConversationDetail,
        tags=["conversations"],
    )
    def get_conversation(
        conversation_id: UUID,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
        store: ConversationStore = Depends(get_conversation_store),  # noqa: B008
    ) -> ConversationDetail:
        if "conversations:read" not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to read conversations",
            )
        try:
            return store.get_conversation(
                tenant_id=principal.tenant_id,
                owner_id=principal.subject,
                conversation_id=str(conversation_id),
            )
        except ConversationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            ) from exc

    @app.delete(
        "/v1/conversations/{conversation_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["conversations"],
    )
    def delete_conversation(
        conversation_id: UUID,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
        store: ConversationStore = Depends(get_conversation_store),  # noqa: B008
    ) -> Response:
        if "conversations:delete" not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to delete conversations",
            )
        deleted = store.delete_conversation(
            tenant_id=principal.tenant_id,
            owner_id=principal.subject,
            conversation_id=str(conversation_id),
        )
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.post(
        "/v1/conversations/{conversation_id}/turns",
        response_model=ConversationTurnResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["conversations"],
    )
    def create_conversation_turn(
        conversation_id: UUID,
        body: ConversationTurnRequest,
        response: Response,
        request: Request,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
        store: ConversationStore = Depends(get_conversation_store),  # noqa: B008
        answerer: AnswerService | None = Depends(get_optional_answer_service),  # noqa: B008
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> ConversationTurnResponse:
        required_scopes = {"conversations:read", "conversations:write"}
        if not required_scopes.issubset(principal.scopes):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to create a conversation turn",
            )
        try:
            document_scope = authorization_policy.authorize(principal)
        except AuthorizationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to search documents",
            ) from exc

        conversation_id_value = str(conversation_id)
        idempotency_key = _validated_idempotency_key(idempotency_key)
        request_hash = _conversation_turn_request_hash(body)
        if idempotency_key is not None:
            try:
                cached_turn = store.get_idempotent_turn(
                    tenant_id=principal.tenant_id,
                    owner_id=principal.subject,
                    conversation_id=conversation_id_value,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                )
            except IdempotencyConflictError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc
            if cached_turn is not None:
                response.status_code = status.HTTP_200_OK
                response.headers["Idempotency-Replayed"] = "true"
                return _response_from_idempotent_turn(
                    conversation_id_value, cached_turn
                )

        try:
            detail = store.get_conversation(
                tenant_id=principal.tenant_id,
                owner_id=principal.subject,
                conversation_id=conversation_id_value,
            )
        except ConversationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            ) from exc

        if detail.messages and detail.messages[-1].role != "assistant":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Conversation has an unfinished user message",
            )

        if answerer is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Answer generation is not configured",
            )

        try:
            retrieval_query = _build_retrieval_query(
                retriever, body.question, detail.messages
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        retrieval_request = RetrievalRequest(
            query=retrieval_query,
            top_k=body.top_k,
            file_types=body.file_types,
            tenant_id=document_scope.tenant_id,
            owner_id=document_scope.owner_id,
            document_ids=document_scope.document_ids,
        )

        claim_token: str | None = None
        if idempotency_key is not None:
            try:
                reservation = store.reserve_idempotent_turn(
                    tenant_id=principal.tenant_id,
                    owner_id=principal.subject,
                    conversation_id=conversation_id_value,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                )
            except IdempotencyConflictError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc
            except IdempotencyInProgressError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc
            if reservation.cached_turn is not None:
                response.status_code = status.HTTP_200_OK
                response.headers["Idempotency-Replayed"] = "true"
                return _response_from_idempotent_turn(
                    conversation_id_value, reservation.cached_turn
                )
            claim_token = reservation.claim_token

        def release_turn_claim() -> None:
            if claim_token is not None and idempotency_key is not None:
                try:
                    store.release_idempotent_turn(
                        tenant_id=principal.tenant_id,
                        owner_id=principal.subject,
                        conversation_id=conversation_id_value,
                        idempotency_key=idempotency_key,
                        claim_token=claim_token,
                    )
                except Exception:
                    logger.exception(
                        "Unable to release an idempotency reservation; "
                        "its lease will expire"
                    )

        try:
            generation = answerer.answer(
                retrieval_request,
                conversation_history=detail.messages,
                current_question=body.question,
            )
            if generation.answer.status == "answered" and (
                generation.citation_validation is None
                or not generation.citation_validation.valid
                or generation.semantic_decision is None
                or not generation.semantic_decision.valid
                or generation.semantic_verification is None
            ):
                raise RuntimeError(
                    "Answer service returned factual claims without completed checks"
                )
            answer_markdown = render_markdown_answer(
                generation.answer,
                generation.evidence_context,
            )
        except Exception as exc:
            # No messages have been written yet. Provider/verifier failures are
            # retryable without leaving an incomplete user turn in memory.
            release_turn_claim()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Answer generation failed; this turn was not saved",
            ) from exc

        try:
            _append_pii_alert_events(
                audit_store=app.state.upload_audit_store,
                request_id=request.state.request_id,
                principal=principal,
                reports=generation.security_reports,
                resource_type="conversation_turn",
                resource_id=conversation_id_value,
            )
        except HTTPException:
            release_turn_claim()
            raise

        try:
            if idempotency_key is not None:
                persisted_turn = store.append_idempotent_turn(
                    tenant_id=principal.tenant_id,
                    owner_id=principal.subject,
                    conversation_id=conversation_id_value,
                    user_content=(generation.safe_question if generation.safe_question is not None else body.question),
                    assistant_content=answer_markdown,
                    expected_message_count=detail.conversation.message_count,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                    response_metadata=_turn_response_metadata(
                        generation, answer_markdown, detail.history_truncated
                    ),
                    claim_token=claim_token,
                )
                if persisted_turn.replayed:
                    response.status_code = status.HTTP_200_OK
                    response.headers["Idempotency-Replayed"] = "true"
                return _response_from_idempotent_turn(
                    conversation_id_value, persisted_turn
                )

            user_message, assistant_message = store.append_turn(
                tenant_id=principal.tenant_id,
                owner_id=principal.subject,
                conversation_id=conversation_id_value,
                user_content=(generation.safe_question if generation.safe_question is not None else body.question),
                assistant_content=answer_markdown,
                expected_message_count=detail.conversation.message_count,
            )
        except ConversationNotFoundError as exc:
            release_turn_claim()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            ) from exc
        except ConversationConflictError as exc:
            release_turn_claim()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Conversation changed during generation; retry this turn",
            ) from exc
        except ConversationLimitError as exc:
            release_turn_claim()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except IdempotencyConflictError as exc:
            release_turn_claim()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except IdempotencyReservationLostError as exc:
            release_turn_claim()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            release_turn_claim()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except Exception:
            release_turn_claim()
            raise

        return ConversationTurnResponse(
            conversation_id=conversation_id_value,
            user_message=user_message,
            assistant_message=assistant_message,
            answer=generation.answer,
            answer_markdown=answer_markdown,
            evidence_decision=generation.evidence_decision,
            history_truncated=detail.history_truncated,
            provider=generation.provider,
            model=generation.model,
        )

    @app.post(
        "/v1/conversations/{conversation_id}/turns/stream",
        response_class=StreamingResponse,
        tags=["conversations"],
        summary="Stream a verified conversation turn using server-sent events",
    )
    def create_conversation_turn_stream(
        conversation_id: UUID,
        body: ConversationTurnRequest,
        request: Request,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
        store: ConversationStore = Depends(get_conversation_store),  # noqa: B008
        answerer: AnswerService | None = Depends(get_optional_answer_service),  # noqa: B008
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> StreamingResponse:
        """Stream progress but withhold answer content until all checks pass."""

        required_scopes = {"conversations:read", "conversations:write"}
        if not required_scopes.issubset(principal.scopes):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to create a conversation turn",
            )
        try:
            document_scope = authorization_policy.authorize(principal)
        except AuthorizationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to search documents",
            ) from exc

        conversation_id_value = str(conversation_id)
        idempotency_key = _validated_idempotency_key(idempotency_key)
        request_hash = _conversation_turn_request_hash(body)
        if idempotency_key is not None:
            try:
                cached_turn = store.get_idempotent_turn(
                    tenant_id=principal.tenant_id,
                    owner_id=principal.subject,
                    conversation_id=conversation_id_value,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                )
            except IdempotencyConflictError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc
            if cached_turn is not None:
                completed = _response_from_idempotent_turn(
                    conversation_id_value, cached_turn
                )

                def replay_stream():
                    yield _sse_event(
                        "turn.started", {"conversation_id": conversation_id_value}
                    )
                    yield _sse_event("turn.replayed", {"status": completed.answer.status})
                    yield _sse_event("turn.completed", completed.model_dump(mode="json"))

                return StreamingResponse(
                    replay_stream(),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                        "Idempotency-Replayed": "true",
                    },
                )

        try:
            detail = store.get_conversation(
                tenant_id=principal.tenant_id,
                owner_id=principal.subject,
                conversation_id=conversation_id_value,
            )
        except ConversationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            ) from exc

        if detail.messages and detail.messages[-1].role != "assistant":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Conversation has an unfinished user message",
            )

        if answerer is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Answer generation is not configured",
            )

        try:
            retrieval_query = _build_retrieval_query(
                retriever, body.question, detail.messages
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        retrieval_request = RetrievalRequest(
            query=retrieval_query,
            top_k=body.top_k,
            file_types=body.file_types,
            tenant_id=document_scope.tenant_id,
            owner_id=document_scope.owner_id,
            document_ids=document_scope.document_ids,
        )

        claim_token: str | None = None
        if idempotency_key is not None:
            try:
                reservation = store.reserve_idempotent_turn(
                    tenant_id=principal.tenant_id,
                    owner_id=principal.subject,
                    conversation_id=conversation_id_value,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                )
            except IdempotencyConflictError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc
            except IdempotencyInProgressError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc
            if reservation.cached_turn is not None:
                completed = _response_from_idempotent_turn(
                    conversation_id_value, reservation.cached_turn
                )

                def replay_stream():
                    yield _sse_event(
                        "turn.started", {"conversation_id": conversation_id_value}
                    )
                    yield _sse_event("turn.replayed", {"status": completed.answer.status})
                    yield _sse_event("turn.completed", completed.model_dump(mode="json"))

                return StreamingResponse(
                    replay_stream(),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                        "Idempotency-Replayed": "true",
                    },
                )
            claim_token = reservation.claim_token

        def event_stream():
            generation: AnswerGenerationResponse | None = None
            generation_events = None
            yield _sse_event(
                "turn.started",
                {"conversation_id": conversation_id_value},
            )
            try:
                stream_method = getattr(answerer, "answer_stream", None)
                if callable(stream_method):
                    generation_events = stream_method(
                        retrieval_request,
                        conversation_history=detail.messages,
                        current_question=body.question,
                    )
                    for event in generation_events:
                        if event.response is not None:
                            generation = event.response
                        yield _sse_event(event.event, event.data)
                else:
                    # Compatibility for injected test services and adapters
                    # that implement only the original synchronous contract.
                    yield _sse_event("generation.started", {})
                    generation = answerer.answer(
                        retrieval_request,
                        conversation_history=detail.messages,
                        current_question=body.question,
                    )
                    yield _sse_event(
                        "answer.verified",
                        {"status": generation.answer.status},
                    )

                if generation is None:
                    raise RuntimeError(
                        "Answer stream ended without a verified response"
                    )
                if generation.answer.status == "answered" and (
                    generation.citation_validation is None
                    or not generation.citation_validation.valid
                    or generation.semantic_decision is None
                    or not generation.semantic_decision.valid
                    or generation.semantic_verification is None
                ):
                    raise RuntimeError(
                        "Answer service returned factual claims without completed checks"
                    )
                answer_markdown = render_markdown_answer(
                    generation.answer,
                    generation.evidence_context,
                )
            except GeneratorExit:
                raise
            except Exception:  # noqa: BLE001 - convert post-header failures to SSE errors
                yield _sse_event(
                    "turn.error",
                    {
                        "code": "generation_failed",
                        "message": "Answer generation failed; this turn was not saved",
                    },
                )
                return
            finally:
                close_events = getattr(generation_events, "close", None)
                if callable(close_events):
                    close_events()

            try:
                _append_pii_alert_events(
                    audit_store=app.state.upload_audit_store,
                    request_id=request.state.request_id,
                    principal=principal,
                    reports=generation.security_reports,
                    resource_type="conversation_turn",
                    resource_id=conversation_id_value,
                )
            except HTTPException:
                yield _sse_event(
                    "turn.error",
                    {
                        "code": "security_audit_unavailable",
                        "message": "PII alert audit storage is unavailable; this turn was not saved",
                    },
                )
                return

            try:
                if idempotency_key is not None:
                    persisted_turn = store.append_idempotent_turn(
                        tenant_id=principal.tenant_id,
                        owner_id=principal.subject,
                        conversation_id=conversation_id_value,
                        user_content=(generation.safe_question if generation.safe_question is not None else body.question),
                        assistant_content=answer_markdown,
                        expected_message_count=detail.conversation.message_count,
                        idempotency_key=idempotency_key,
                        request_hash=request_hash,
                        response_metadata=_turn_response_metadata(
                            generation, answer_markdown, detail.history_truncated
                        ),
                        claim_token=claim_token,
                    )
                    completed = _response_from_idempotent_turn(
                        conversation_id_value, persisted_turn
                    )
                    if persisted_turn.replayed:
                        yield _sse_event(
                            "turn.replayed", {"status": completed.answer.status}
                        )
                else:
                    user_message, assistant_message = store.append_turn(
                        tenant_id=principal.tenant_id,
                        owner_id=principal.subject,
                        conversation_id=conversation_id_value,
                        user_content=(generation.safe_question if generation.safe_question is not None else body.question),
                        assistant_content=answer_markdown,
                        expected_message_count=detail.conversation.message_count,
                    )
                    completed = ConversationTurnResponse(
                        conversation_id=conversation_id_value,
                        user_message=user_message,
                        assistant_message=assistant_message,
                        answer=generation.answer,
                        answer_markdown=answer_markdown,
                        evidence_decision=generation.evidence_decision,
                        history_truncated=detail.history_truncated,
                        provider=generation.provider,
                        model=generation.model,
                    )
            except ConversationNotFoundError:
                yield _sse_event(
                    "turn.error", {"code": "conversation_not_found"}
                )
                return
            except ConversationConflictError:
                yield _sse_event(
                    "turn.error",
                    {
                        "code": "conversation_conflict",
                        "message": "Conversation changed during generation; retry this turn",
                    },
                )
                return
            except ConversationLimitError:
                yield _sse_event("turn.error", {"code": "conversation_limit"})
                return
            except IdempotencyConflictError:
                yield _sse_event(
                    "turn.error", {"code": "idempotency_conflict"}
                )
                return
            except IdempotencyReservationLostError:
                yield _sse_event(
                    "turn.error", {"code": "idempotency_reservation_lost"}
                )
                return
            except ValueError:
                yield _sse_event("turn.error", {"code": "invalid_turn"})
                return
            yield _sse_event("turn.completed", completed.model_dump(mode="json"))

        def guarded_event_stream():
            try:
                yield from event_stream()
            finally:
                if claim_token is not None and idempotency_key is not None:
                    try:
                        store.release_idempotent_turn(
                            tenant_id=principal.tenant_id,
                            owner_id=principal.subject,
                            conversation_id=conversation_id_value,
                            idempotency_key=idempotency_key,
                            claim_token=claim_token,
                        )
                    except Exception:
                        logger.exception(
                            "Unable to release an idempotency reservation; "
                            "its lease will expire"
                        )

        return StreamingResponse(
            guarded_event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app
