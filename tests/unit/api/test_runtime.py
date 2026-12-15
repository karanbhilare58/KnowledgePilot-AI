import pytest

from backend.api.runtime import validate_qdrant_url


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:6333",
        "http://127.0.0.1:6333",
        "http://[::1]:6333",
        "https://qdrant.example.com:6333",
    ],
)
def test_accepts_loopback_http_and_remote_https_qdrant_urls(url):
    assert validate_qdrant_url(url) == url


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
        validate_qdrant_url(url)