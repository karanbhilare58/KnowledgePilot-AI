"""FastAPI application factory with mandatory authentication and tenant scoping."""

from __future__ import annotations

from typing import Protocol

from fastapi import Depends, FastAPI, HTTPException, status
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


def create_app(
    retriever: RetrievalService,
    token_verifier: TokenVerifier,
    authorization_policy: DocumentAuthorizationPolicy,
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

    return app