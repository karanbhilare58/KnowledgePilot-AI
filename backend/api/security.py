"""OIDC/JWKS bearer-token verification and authenticated principal contracts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

import jwt
from pydantic import BaseModel, ConfigDict, Field

ASYMMETRIC_JWT_ALGORITHMS = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "EdDSA"}
)


class AuthenticationError(ValueError):
    """Raised when a bearer token is missing, invalid, or expired."""


class AuthenticationServiceUnavailable(RuntimeError):
    """Raised when signing keys cannot be fetched from the identity provider."""


class AuthenticatedPrincipal(BaseModel):
    """Identity claims accepted only after signature and standard JWT checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    scopes: frozenset[str] = Field(default_factory=frozenset)


@dataclass(frozen=True)
class JWTSettings:
    """Trusted OIDC/JWKS validation settings supplied by deployment config."""

    jwks_url: str
    issuer: str
    audience: str
    algorithms: tuple[str, ...] = ("RS256",)
    leeway_seconds: int = 30

    def __post_init__(self) -> None:
        jwks = urlsplit(self.jwks_url)
        if (
            jwks.scheme != "https"
            or not jwks.hostname
            or jwks.username is not None
            or jwks.password is not None
            or jwks.query
            or jwks.fragment
        ):
            raise ValueError("jwks_url must use HTTPS")
        issuer = urlsplit(self.issuer)
        if (
            issuer.scheme != "https"
            or not issuer.hostname
            or issuer.username is not None
            or issuer.password is not None
            or issuer.query
            or issuer.fragment
        ):
            raise ValueError("issuer must be an HTTPS URL")
        if not self.audience.strip():
            raise ValueError("audience cannot be empty")
        if not self.algorithms:
            raise ValueError("At least one JWT algorithm must be configured")
        unsupported = set(self.algorithms) - ASYMMETRIC_JWT_ALGORITHMS
        if unsupported:
            raise ValueError(
                "Only explicitly supported asymmetric JWT algorithms are allowed: "
                + ", ".join(sorted(unsupported))
            )
        if self.leeway_seconds < 0 or self.leeway_seconds > 300:
            raise ValueError("leeway_seconds must be between 0 and 300")

    @classmethod
    def from_environment(cls) -> JWTSettings:
        """Load mandatory OIDC settings; missing config never disables auth."""

        jwks_url = os.getenv("AUTH_JWKS_URL", "").strip()
        issuer = os.getenv("AUTH_ISSUER", "").strip()
        audience = os.getenv("AUTH_AUDIENCE", "").strip()
        if not jwks_url or not issuer or not audience:
            raise ValueError(
                "AUTH_JWKS_URL, AUTH_ISSUER, and AUTH_AUDIENCE must all be set"
            )

        algorithms = tuple(
            value.strip()
            for value in os.getenv("AUTH_JWT_ALGORITHMS", "RS256").split(",")
            if value.strip()
        )
        leeway = int(os.getenv("AUTH_JWT_LEEWAY_SECONDS", "30"))
        return cls(
            jwks_url=jwks_url,
            issuer=issuer,
            audience=audience,
            algorithms=algorithms,
            leeway_seconds=leeway,
        )


class SigningKeyProvider(Protocol):
    """Minimal PyJWT JWKS client interface, injectable for deterministic tests."""

    def get_signing_key_from_jwt(self, token: str) -> Any:
        """Return the trusted public key selected by the token's key ID."""


class JWTAuthenticator:
    """Verify OIDC JWTs using a fixed algorithm allow-list and a JWKS endpoint.

    This class never decodes claims without signature verification. It requires
    issuer, audience, subject, tenant, issued-at, and expiration claims. Key
    retrieval failures are distinguished from invalid credentials so callers
    can return 503 rather than treating an identity-provider outage as a 401.
    """

    def __init__(
        self,
        settings: JWTSettings,
        *,
        signing_key_provider: SigningKeyProvider | None = None,
    ) -> None:
        self.settings = settings
        self._signing_key_provider = signing_key_provider or jwt.PyJWKClient(
            settings.jwks_url,
            cache_keys=True,
        )

    def verify(self, token: str) -> AuthenticatedPrincipal:
        """Validate a signed JWT and return its trusted identity and scopes."""

        if not token or len(token) > 8_192:
            raise AuthenticationError("Bearer token is missing or too large")

        try:
            header = jwt.get_unverified_header(token)
            algorithm = header.get("alg")
            if algorithm not in self.settings.algorithms:
                raise AuthenticationError("JWT algorithm is not allowed")
            if not isinstance(header.get("kid"), str) or not header["kid"].strip():
                raise AuthenticationError("JWT header is missing a key ID")

            signing_key = self._signing_key_provider.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=list(self.settings.algorithms),
                audience=self.settings.audience,
                issuer=self.settings.issuer,
                leeway=self.settings.leeway_seconds,
                options={
                    "require": ["exp", "iat", "sub", "tenant_id", "iss", "aud"],
                },
            )
        except AuthenticationError:
            raise
        except jwt.PyJWKClientConnectionError as exc:
            raise AuthenticationServiceUnavailable(
                "Identity provider signing keys are unavailable"
            ) from exc
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Bearer token is invalid") from exc

        subject = claims.get("sub")
        tenant_id = claims.get("tenant_id")
        if not isinstance(subject, str) or not subject.strip():
            raise AuthenticationError("JWT subject claim is invalid")
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise AuthenticationError("JWT tenant claim is invalid")

        raw_scopes = claims.get("scope", claims.get("scp", []))
        if isinstance(raw_scopes, str):
            scopes = raw_scopes.split()
        elif isinstance(raw_scopes, list) and all(
            isinstance(scope, str) for scope in raw_scopes
        ):
            scopes = raw_scopes
        else:
            raise AuthenticationError("JWT scope claim is invalid")

        return AuthenticatedPrincipal(
            subject=subject.strip(),
            tenant_id=tenant_id.strip(),
            scopes=frozenset(scope for scope in scopes if scope),
        )