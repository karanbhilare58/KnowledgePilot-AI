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
JWKS_CACHE_LIFESPAN_SECONDS = 300
JWKS_REFRESH_COOLDOWN_SECONDS = 30
DEFAULT_JWKS_TIMEOUT_SECONDS = 5
MIN_JWKS_TIMEOUT_SECONDS = 1
MAX_JWKS_TIMEOUT_SECONDS = 30


def _validate_https_url(value: str, *, setting_name: str) -> None:
    """Validate a configured HTTPS endpoint, including any explicit port."""

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError(
            f"{setting_name} must be a valid HTTPS URL with a valid port"
        ) from exc

    if (
        parsed.scheme != "https"
        or not hostname
        or any(character.isspace() for character in value)
        or parsed.netloc.endswith(":")
        or parsed.username is not None
        or parsed.password is not None
        or "?" in value
        or "#" in value
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{setting_name} must use HTTPS without credentials or query data")
    if port is not None and not 1 <= port <= 65_535:
        raise ValueError(f"{setting_name} port must be between 1 and 65535")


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
    jwks_timeout_seconds: int = DEFAULT_JWKS_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        _validate_https_url(self.jwks_url, setting_name="jwks_url")
        _validate_https_url(self.issuer, setting_name="issuer")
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
        if (
            isinstance(self.jwks_timeout_seconds, bool)
            or not isinstance(self.jwks_timeout_seconds, int)
            or not MIN_JWKS_TIMEOUT_SECONDS
            <= self.jwks_timeout_seconds
            <= MAX_JWKS_TIMEOUT_SECONDS
        ):
            raise ValueError(
                "jwks_timeout_seconds must be an integer between "
                f"{MIN_JWKS_TIMEOUT_SECONDS} and {MAX_JWKS_TIMEOUT_SECONDS}"
            )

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
        try:
            jwks_timeout = int(
                os.getenv(
                    "AUTH_JWKS_TIMEOUT_SECONDS",
                    str(DEFAULT_JWKS_TIMEOUT_SECONDS),
                ).strip()
            )
        except ValueError as exc:
            raise ValueError("AUTH_JWKS_TIMEOUT_SECONDS must be an integer") from exc
        return cls(
            jwks_url=jwks_url,
            issuer=issuer,
            audience=audience,
            algorithms=algorithms,
            leeway_seconds=leeway,
            jwks_timeout_seconds=jwks_timeout,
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
            # Keep the JWKS-set TTL authoritative. PyJWT's optional per-kid
            # LRU cache has no expiry and can retain a retired key indefinitely.
            cache_keys=False,
            cache_jwk_set=True,
            lifespan=JWKS_CACHE_LIFESPAN_SECONDS,
            timeout=settings.jwks_timeout_seconds,
            # Limit forced refreshes for unknown kid values to resist refresh DoS.
            cooldown_duration=JWKS_REFRESH_COOLDOWN_SECONDS,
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