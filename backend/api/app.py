"""FastAPI application factory with mandatory authentication and tenant scoping."""

from __future__ import annotations

import json
import logging
from hashlib import sha256
from typing import Protocol
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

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
    app.state.conversation_store = conversation_store
    app.state.answer_service = answer_service
    bearer_scheme = HTTPBearer(auto_error=False, bearerFormat="JWT")

    def get_principal(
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
            return token_verifier.verify(credentials.credentials)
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
            if idempotency_key is not None:
                persisted_turn = store.append_idempotent_turn(
                    tenant_id=principal.tenant_id,
                    owner_id=principal.subject,
                    conversation_id=conversation_id_value,
                    user_content=body.question,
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
                user_content=body.question,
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
                if idempotency_key is not None:
                    persisted_turn = store.append_idempotent_turn(
                        tenant_id=principal.tenant_id,
                        owner_id=principal.subject,
                        conversation_id=conversation_id_value,
                        user_content=body.question,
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
                        user_content=body.question,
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