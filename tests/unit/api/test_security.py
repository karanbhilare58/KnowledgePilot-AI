from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from backend.api.security import (
    AuthenticationError,
    AuthenticationServiceUnavailable,
    JWTAuthenticator,
    JWTSettings,
)


@pytest.fixture(scope="module")
def signing_keys():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


class StaticSigningKeyProvider:
    def __init__(self, public_key):
        self.public_key = public_key

    def get_signing_key_from_jwt(self, token):
        return SimpleNamespace(key=self.public_key)


def make_settings(**overrides):
    values = {
        "jwks_url": "https://identity.example.test/.well-known/jwks.json",
        "issuer": "https://identity.example.test/",
        "audience": "knowledgepilot-api",
        "algorithms": ("RS256",),
        "leeway_seconds": 0,
    }
    values.update(overrides)
    return JWTSettings(**values)


def make_token(private_key, **claim_overrides):
    now = datetime.now(UTC)
    claims = {
        "sub": "user-123",
        "tenant_id": "tenant-a",
        "scope": "documents:read",
        "iss": "https://identity.example.test/",
        "aud": "knowledgepilot-api",
        "iat": now,
        "exp": now + timedelta(minutes=5),
    }
    claims.update(claim_overrides)
    if claims.get("scope", "present") is None:
        claims.pop("scope")
    return jwt.encode(
        claims,
        private_key,
        algorithm="RS256",
        headers={"kid": "test-key"},
    )


def make_authenticator(public_key, settings=None):
    return JWTAuthenticator(
        settings or make_settings(),
        signing_key_provider=StaticSigningKeyProvider(public_key),
    )


def test_verifies_signature_issuer_audience_and_required_identity_claims(signing_keys):
    private_key, public_key = signing_keys
    authenticator = make_authenticator(public_key)

    principal = authenticator.verify(make_token(private_key))

    assert principal.subject == "user-123"
    assert principal.tenant_id == "tenant-a"
    assert principal.scopes == frozenset({"documents:read"})


def test_accepts_list_valued_scopes_claim(signing_keys):
    private_key, public_key = signing_keys
    authenticator = make_authenticator(public_key)

    principal = authenticator.verify(
        make_token(private_key, scope=None, scp=["documents:read", "documents:read:any"])
    )

    assert principal.scopes == frozenset({"documents:read", "documents:read:any"})


@pytest.mark.parametrize(
    "claims",
    [
        {"iss": "https://attacker.example/"},
        {"aud": "another-service"},
        {"exp": datetime.now(UTC) - timedelta(minutes=1)},
        {"tenant_id": ""},
        {"sub": ""},
        {"scope": {"documents": "read"}},
    ],
)
def test_rejects_invalid_or_missing_identity_claims(signing_keys, claims):
    private_key, public_key = signing_keys
    token = make_token(private_key, **claims)

    with pytest.raises(AuthenticationError):
        make_authenticator(public_key).verify(token)


def test_rejects_token_signed_by_an_untrusted_key(signing_keys):
    private_key, _ = signing_keys
    attacker_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = make_token(attacker_key)

    with pytest.raises(AuthenticationError):
        make_authenticator(private_key.public_key()).verify(token)


def test_rejects_algorithm_not_in_the_configured_allow_list(signing_keys):
    _, public_key = signing_keys
    token = jwt.encode(
        {
            "sub": "user-123",
            "tenant_id": "tenant-a",
            "iss": "https://identity.example.test/",
            "aud": "knowledgepilot-api",
            "iat": datetime.now(UTC),
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        "symmetric-secret-that-is-not-used",
        algorithm="HS256",
        headers={"kid": "test-key"},
    )

    with pytest.raises(AuthenticationError, match="algorithm is not allowed"):
        make_authenticator(public_key).verify(token)


def test_jwks_network_failure_is_not_misreported_as_bad_credentials(signing_keys):
    private_key, _ = signing_keys

    class UnavailableKeyProvider:
        def get_signing_key_from_jwt(self, token):
            raise jwt.PyJWKClientConnectionError("JWKS unavailable")

    authenticator = JWTAuthenticator(
        make_settings(),
        signing_key_provider=UnavailableKeyProvider(),
    )

    with pytest.raises(AuthenticationServiceUnavailable):
        authenticator.verify(make_token(private_key))


def test_default_jwks_client_uses_expiring_set_cache_and_bounded_timeout(monkeypatch):
    observed = {}
    sentinel = object()

    def fake_jwks_client(uri, **kwargs):
        observed["uri"] = uri
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(jwt, "PyJWKClient", fake_jwks_client)
    settings = make_settings(jwks_timeout_seconds=7)

    authenticator = JWTAuthenticator(settings)

    assert authenticator._signing_key_provider is sentinel
    assert observed == {
        "uri": settings.jwks_url,
        "cache_keys": False,
        "cache_jwk_set": True,
        "lifespan": 300,
        "timeout": 7,
        "cooldown_duration": 30,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"jwks_url": "http://identity.example.test/jwks"},
        {"jwks_url": "https:///jwks"},
        {"jwks_url": "https://user:password@identity.example.test/jwks"},
        {"jwks_url": "https://identity.example.test/jwks?token=secret"},
        {"jwks_url": "https://identity.example.test/jwks?"},
        {"jwks_url": "https://identity.example.test:/jwks"},
        {"jwks_url": "https://identity.example.test:0/jwks"},
        {"jwks_url": "https://identity.example.test:65536/jwks"},
        {"jwks_url": "https://identity.example.test:not-a-port/jwks"},
        {"jwks_url": "https://[2001:db8::1/jwks"},
        {"issuer": "https://identity.example.test:0/"},
        {"issuer": "https://identity.example.test:/"},
        {"issuer": "https://identity.example.test:65536/"},
        {"issuer": "https://identity.example.test:not-a-port/"},
        {"issuer": "https://[2001:db8::1/"},
        {"issuer": "https://identity.example.test/#"},
        {"issuer": " "},
        {"issuer": "http://identity.example.test/"},
        {"issuer": "https://user:password@identity.example.test/"},
        {"audience": " "},
        {"algorithms": ()},
        {"algorithms": ("HS256",)},
        {"leeway_seconds": 301},
        {"jwks_timeout_seconds": 0},
        {"jwks_timeout_seconds": 31},
        {"jwks_timeout_seconds": -1},
    ],
)
def test_rejects_unsafe_authentication_configuration(overrides):
    with pytest.raises(ValueError):
        make_settings(**overrides)


def test_environment_configuration_fails_closed_when_values_are_missing(monkeypatch):
    for variable in ("AUTH_JWKS_URL", "AUTH_ISSUER", "AUTH_AUDIENCE"):
        monkeypatch.delenv(variable, raising=False)

    with pytest.raises(ValueError, match="must all be set"):
        JWTSettings.from_environment()


def set_required_auth_environment(monkeypatch):
    monkeypatch.setenv(
        "AUTH_JWKS_URL", "https://identity.example.test/.well-known/jwks.json"
    )
    monkeypatch.setenv("AUTH_ISSUER", "https://identity.example.test/")
    monkeypatch.setenv("AUTH_AUDIENCE", "knowledgepilot-api")


def test_jwks_timeout_environment_defaults_to_five_seconds(monkeypatch):
    set_required_auth_environment(monkeypatch)
    monkeypatch.delenv("AUTH_JWKS_TIMEOUT_SECONDS", raising=False)

    settings = JWTSettings.from_environment()

    assert settings.jwks_timeout_seconds == 5


def test_jwks_timeout_environment_accepts_configured_value(monkeypatch):
    set_required_auth_environment(monkeypatch)
    monkeypatch.setenv("AUTH_JWKS_TIMEOUT_SECONDS", "12")

    settings = JWTSettings.from_environment()

    assert settings.jwks_timeout_seconds == 12


@pytest.mark.parametrize("value", ["not-an-integer", "0", "31", "-1"])
def test_rejects_invalid_jwks_timeout_environment_value(monkeypatch, value):
    set_required_auth_environment(monkeypatch)
    monkeypatch.setenv("AUTH_JWKS_TIMEOUT_SECONDS", value)

    with pytest.raises(ValueError, match="AUTH_JWKS_TIMEOUT_SECONDS|jwks_timeout_seconds"):
        JWTSettings.from_environment()
