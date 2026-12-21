"""Authenticated API boundary for tenant-scoped KnowledgePilot retrieval."""

from backend.api.app import (
    ConversationCreateRequest,
    ConversationTurnRequest,
    SearchRequest,
    create_app,
)
from backend.api.ingestion import (
    DocumentIngestionResult,
    DocumentIngestionService,
    apply_principal_scope,
)
from backend.api.scope import (
    AuthorizationError,
    AuthorizedDocumentScope,
    TenantOwnerDocumentPolicy,
)
from backend.api.security import (
    AuthenticatedPrincipal,
    AuthenticationError,
    AuthenticationServiceUnavailable,
    JWTAuthenticator,
    JWTSettings,
)

__all__ = [
    "AuthenticatedPrincipal",
    "AuthenticationError",
    "AuthenticationServiceUnavailable",
    "AuthorizationError",
    "AuthorizedDocumentScope",
    "ConversationCreateRequest",
    "ConversationTurnRequest",
    "DocumentIngestionResult",
    "DocumentIngestionService",
    "JWTAuthenticator",
    "JWTSettings",
    "SearchRequest",
    "TenantOwnerDocumentPolicy",
    "apply_principal_scope",
    "create_app",
]