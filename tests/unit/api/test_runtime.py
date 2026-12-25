import pytest

from backend.api import runtime
from backend.api.runtime import validate_qdrant_url


@pytest.mark.parametrize(
    ("url", "api_key"),
    [
        ("http://localhost:6333", None),
        ("http://127.0.0.1:6333", None),
        ("http://[::1]:6333", None),
        ("https://qdrant.example.com:6333", "test-api-key"),
    ],
)
def test_accepts_loopback_http_and_authenticated_remote_https_qdrant_urls(url, api_key):
    assert validate_qdrant_url(url, api_key=api_key) == url


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_rejects_remote_https_qdrant_without_nonblank_api_key(api_key):
    with pytest.raises(ValueError, match="QDRANT_API_KEY must be set"):
        validate_qdrant_url("https://qdrant.example.com:6333", api_key=api_key)


@pytest.mark.parametrize(
    "url",
    [
        "http://qdrant.example.com:6333",
        "ftp://qdrant.example.com/data",
        "https:///missing-host",
        "https://user:password@qdrant.example.com:6333",
        "https://qdrant.example.com:6333?api_key=secret",
        "https://qdrant.example.com:6333#fragment",
        "https://qdrant.example.com:99999",
        "https://[invalid-ipv6]:6333",
    ],
)
def test_rejects_insecure_or_malformed_qdrant_urls(url):
    with pytest.raises(ValueError):
        validate_qdrant_url(url, api_key="test-api-key")


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_runtime_feature_flags_accept_true_values(monkeypatch, value):
    monkeypatch.setenv("FEATURE_ENABLED", value)
    assert runtime._environment_flag("FEATURE_ENABLED") is True


@pytest.mark.parametrize("value", ["0", "false", "NO", "off"])
def test_runtime_feature_flags_accept_false_values(monkeypatch, value):
    monkeypatch.setenv("FEATURE_ENABLED", value)
    assert runtime._environment_flag("FEATURE_ENABLED") is False


def test_runtime_feature_flags_reject_ambiguous_values(monkeypatch):
    monkeypatch.setenv("FEATURE_ENABLED", "sometimes")
    with pytest.raises(ValueError, match="must be a boolean"):
        runtime._environment_flag("FEATURE_ENABLED")


def test_optional_pii_worker_stays_disabled_by_default(monkeypatch):
    monkeypatch.delenv("PII_DLP_ENABLED", raising=False)
    client, engine = runtime._build_pii_policy_engine()
    assert client is None
    assert engine is None


def test_pii_worker_environment_config_is_validated_and_injected(monkeypatch):
    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setenv("PII_DLP_ENABLED", "true")
    monkeypatch.setenv("PII_DLP_DEFAULT_ACTION", "block")
    monkeypatch.setenv(
        "PII_DLP_SURFACE_ACTIONS",
        '{"document_ingestion":"redact","generated_output":"alert"}',
    )
    monkeypatch.setattr(runtime, "PiiDlpClient", FakeClient)

    client, engine = runtime._build_pii_policy_engine()

    assert isinstance(client, FakeClient)
    assert client.kwargs["request_timeout_seconds"] == 30.0
    assert engine is not None
    assert engine.action_for("user_input") == "block"
    assert engine.action_for("document_ingestion") == "redact"
    assert engine.action_for("generated_output") == "alert"


def test_pii_worker_environment_rejects_invalid_surface_action_json(monkeypatch):
    monkeypatch.setenv("PII_DLP_ENABLED", "true")
    monkeypatch.setenv("PII_DLP_SURFACE_ACTIONS", "not-json")
    with pytest.raises(ValueError, match="valid JSON"):
        runtime._build_pii_policy_engine()
