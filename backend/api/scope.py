"""Authorization policies that derive retrieval filters from verified identity."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from backend.api.security import AuthenticatedPrincipal


class AuthorizationError(PermissionError):
    """Raised when an authenticated principal lacks a required permission."""


class AuthorizedDocumentScope(BaseModel):
    """Server-derived filters that must be applied to every retrieval branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(min_length=1)
    owner_id: str | None = Field(default=None, min_length=1)
    document_ids: list[str] | None = None


class DocumentAuthorizationPolicy(Protocol):
    """Derive an authorized document scope from a verified principal."""

    def authorize(self, principal: AuthenticatedPrincipal) -> AuthorizedDocumentScope:
        """Return the only document scope allowed for this request."""


class TenantOwnerDocumentPolicy:
    """Default policy: owners read their documents; tenant readers can read all.

    Required scope: ``documents:read``.
    Optional elevated scope: ``documents:read:any`` permits reading every
    document in the principal's tenant. It never removes the tenant filter.
    """

    def authorize(self, principal: AuthenticatedPrincipal) -> AuthorizedDocumentScope:
        if "documents:read" not in principal.scopes:
            raise AuthorizationError("Principal lacks documents:read scope")

        owner_id = (
            None
            if "documents:read:any" in principal.scopes
            else principal.subject
        )
        return AuthorizedDocumentScope(
            tenant_id=principal.tenant_id,
            owner_id=owner_id,
        )