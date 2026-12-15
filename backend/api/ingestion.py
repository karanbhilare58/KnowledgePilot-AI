"""Bind trusted ownership metadata before documents are chunked and indexed."""

from backend.api.security import AuthenticatedPrincipal
from backend.ingestion.schema import Document


def apply_principal_scope(
    document: Document,
    principal: AuthenticatedPrincipal,
) -> Document:
    """Copy a loaded document with tenant/owner values from verified identity.

    File contents and loader metadata are untrusted. This helper deliberately
    overwrites any tenant/owner values already present on the loaded document;
    callers must invoke it after parsing and before normalization/chunking.
    """

    return document.model_copy(
        update={
            "tenant_id": principal.tenant_id,
            "owner_id": principal.subject,
        }
    )