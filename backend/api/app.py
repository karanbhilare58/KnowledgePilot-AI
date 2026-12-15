"""FastAPI application factory with mandatory authentication and tenant scoping."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    ConversationDetail,
    ConversationLimitError,
    ConversationMessage,
    ConversationNotFoundError,
    ConversationSummary,
)
from backend.conversations.sqlite_store import ConversationStore
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse


class TokenVerifier(Protocol):
    """Authenticate a raw bearer token and return trusted principal claims."""

    def verify(self, token: str) -> AuthenticatedPrincipal:
        """Verify the token's signature and claims."""


class RetrievalService(Protocol):
    """Search interface accepted by the API factory."""

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Retrieve evidence using the supplied server-derived scope."""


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


class ConversationMessageCreateRequest(BaseModel):
    """Public input accepts content only; the role is always derived as user."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=8_000)

    @field_validator("content")
    @classmethod
    def normalize_content(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("content cannot contain only whitespace")
        return normalized


def create_app(
    retriever: RetrievalService,
    token_verifier: TokenVerifier,
    authorization_policy: DocumentAuthorizationPolicy,
    conversation_store: ConversationStore | None = None,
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

        retrieval_request = RetrievalRequest(
            query=body.query,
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

    @app.post(
        "/v1/conversations/{conversation_id}/messages",
        response_model=ConversationMessage,
        status_code=status.HTTP_201_CREATED,
        tags=["conversations"],
    )
    def append_user_message(
        conversation_id: UUID,
        body: ConversationMessageCreateRequest,
        principal: AuthenticatedPrincipal = Depends(get_principal),  # noqa: B008
        store: ConversationStore = Depends(get_conversation_store),  # noqa: B008
    ) -> ConversationMessage:
        if "conversations:write" not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permission to append conversation messages",
            )
        try:
            return store.append_message(
                tenant_id=principal.tenant_id,
                owner_id=principal.subject,
                conversation_id=str(conversation_id),
                role="user",
                content=body.content,
            )
        except ConversationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            ) from exc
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

    return app