import pytest

from backend.api import runtime
from backend.api.audit import SQLiteUploadAuditStore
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


def test_pii_audit_forwarding_stays_disabled_without_endpoint(monkeypatch, tmp_path):
    monkeypatch.delenv("PII_AUDIT_FORWARD_URL", raising=False)
    monkeypatch.delenv("PII_AUDIT_FORWARD_BEARER_TOKEN", raising=False)
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")

    assert runtime._build_pii_audit_forwarder(store) is None
    store.close()


def test_pii_audit_forwarding_requires_bearer_token(monkeypatch, tmp_path):
    monkeypatch.setenv("PII_AUDIT_FORWARD_URL", "https://audit.example.com/events")
    monkeypatch.delenv("PII_AUDIT_FORWARD_BEARER_TOKEN", raising=False)
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")

    with pytest.raises(ValueError, match="BEARER_TOKEN is required"):
        runtime._build_pii_audit_forwarder(store)
    store.close()


def test_pii_audit_forwarding_rejects_lease_shorter_than_batch_timeout(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("PII_AUDIT_FORWARD_URL", "https://audit.example.com/events")
    monkeypatch.setenv("PII_AUDIT_FORWARD_BEARER_TOKEN", "test-token")
    monkeypatch.setenv("PII_AUDIT_FORWARD_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("PII_AUDIT_FORWARD_BATCH_SIZE", "25")
    monkeypatch.setenv("PII_AUDIT_FORWARD_LEASE_SECONDS", "129")

    class UnexpectedSink:
        def __init__(self, *args, **kwargs):
            pytest.fail("Sink must not be created for an invalid lease")

    monkeypatch.setattr(runtime, "HttpPiiAuditSink", UnexpectedSink)
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")

    with pytest.raises(ValueError, match="between 130 and 3600"):
        runtime._build_pii_audit_forwarder(store)
    store.close()


def test_pii_audit_forwarder_closes_sink_if_worker_construction_fails(
    monkeypatch, tmp_path
):
    class FakeSink:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def close(self):
            self.closed = True

    sink = FakeSink()

    def make_sink(*args, **kwargs):
        return sink

    def fail_forwarder(*args, **kwargs):
        raise RuntimeError("simulated forwarder construction failure")

    monkeypatch.setenv("PII_AUDIT_FORWARD_URL", "https://audit.example.com/events")
    monkeypatch.setenv("PII_AUDIT_FORWARD_BEARER_TOKEN", "test-token")
    monkeypatch.setattr(runtime, "HttpPiiAuditSink", make_sink)
    monkeypatch.setattr(runtime, "PiiAuditOutboxForwarder", fail_forwarder)
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")

    with pytest.raises(RuntimeError, match="simulated forwarder construction failure"):
        runtime._build_pii_audit_forwarder(store)

    assert sink.closed is True
    store.close()


def test_pii_audit_forwarder_runtime_configuration(monkeypatch, tmp_path):
    class FakeSink:
        def __init__(self, endpoint, bearer_token, **kwargs):
            self.endpoint = endpoint
            self.bearer_token = bearer_token
            self.kwargs = kwargs
            self.closed = False

        def send(self, event):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setenv("PII_AUDIT_FORWARD_URL", "https://audit.example.com/events")
    monkeypatch.setenv("PII_AUDIT_FORWARD_BEARER_TOKEN", "test-token")
    monkeypatch.setenv("PII_AUDIT_FORWARD_TIMEOUT_SECONDS", "4")
    monkeypatch.setenv("PII_AUDIT_FORWARD_POLL_SECONDS", "3")
    monkeypatch.setenv("PII_AUDIT_FORWARD_BATCH_SIZE", "10")
    monkeypatch.setenv("PII_AUDIT_FORWARD_LEASE_SECONDS", "90")
    monkeypatch.setenv("PII_AUDIT_FORWARD_MAX_ATTEMPTS", "6")
    monkeypatch.setattr(runtime, "HttpPiiAuditSink", FakeSink)
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")

    forwarder = runtime._build_pii_audit_forwarder(store)

    assert forwarder is not None
    assert forwarder.poll_interval_seconds == 3
    assert forwarder.batch_size == 10
    assert forwarder.lease_seconds == 90
    assert forwarder.max_attempts == 6
    forwarder.stop()
    store.close()
