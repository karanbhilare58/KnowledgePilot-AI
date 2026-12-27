"""Opt-in OIDC/JWKS integration checks against the configured identity provider.

Provide short-lived, dedicated test tokens through the environment. The test
never prints tokens or decoded claims. One token must carry ``documents:read``;
one must be valid for the same issuer/audience but omit that scope; and one must
be signed by the configured issuer while carrying a different audience.
"""

from __future__ import annotations

import os

import pytest

from backend.api.scope import AuthorizationError, TenantOwnerDocumentPolicy
from backend.api.security import AuthenticationError, JWTAuthenticator, JWTSettings

_REQUIRED_ENV = (
    "AUTH_JWKS_URL",
    "AUTH_ISSUER",
    "AUTH_AUDIENCE",
    "AUTH_TEST_ACCEPTED_TOKEN",
    "AUTH_TEST_NO_READ_SCOPE_TOKEN",
    "AUTH_TEST_WRONG_AUDIENCE_TOKEN",
)
_MISSING_ENV = tuple(name for name in _REQUIRED_ENV if not os.getenv(name, "").strip())

pytestmark = pytest.mark.skipif(
    bool(_MISSING_ENV),
    reason="Configure the real OIDC endpoint and three short-lived test tokens to run",
)


def _authenticator() -> JWTAuthenticator:
    return JWTAuthenticator(JWTSettings.from_environment())


def test_real_oidc_accepts_configured_issuer_audience_and_required_scope():
    principal = _authenticator().verify(os.environ["AUTH_TEST_ACCEPTED_TOKEN"])

    assert "documents:read" in principal.scopes
    scope = TenantOwnerDocumentPolicy().authorize(principal)
    assert scope.tenant_id == principal.tenant_id
    assert scope.owner_id == principal.subject


def test_real_oidc_token_without_document_read_scope_is_denied():
    authenticator = _authenticator()
    accepted_principal = authenticator.verify(os.environ["AUTH_TEST_ACCEPTED_TOKEN"])
    principal = authenticator.verify(os.environ["AUTH_TEST_NO_READ_SCOPE_TOKEN"])

    assert principal.subject == accepted_principal.subject
    assert principal.tenant_id == accepted_principal.tenant_id
    assert "documents:read" not in principal.scopes
    with pytest.raises(AuthorizationError):
        TenantOwnerDocumentPolicy().authorize(principal)


def test_real_oidc_rejects_token_for_wrong_audience():
    with pytest.raises(AuthenticationError):
        _authenticator().verify(os.environ["AUTH_TEST_WRONG_AUDIENCE_TOKEN"])
