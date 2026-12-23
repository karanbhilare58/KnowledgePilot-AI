import pytest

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
