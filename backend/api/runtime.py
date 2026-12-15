"""Environment-backed runtime composition for the HTTP API."""

from __future__ import annotations

import os
from ipaddress import ip_address
from urllib.parse import urlsplit

from fastapi import FastAPI
from qdrant_client import QdrantClient

from backend.api.app import create_app
from backend.api.scope import TenantOwnerDocumentPolicy
from backend.api.security import JWTAuthenticator, JWTSettings
from backend.ingestion.embedding import (
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
)
from backend.retrieval import DenseRetriever
from backend.vectorstore import QdrantVectorStore


def validate_qdrant_url(value: str) -> str:
    """Allow HTTPS for remote Qdrant and HTTP only for loopback development."""

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("QDRANT_URL is not a valid URL") from exc

    if (
        not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.scheme not in {"http", "https"}
    ):
        raise ValueError("QDRANT_URL must be an HTTP(S) URL without embedded credentials")

    is_loopback = hostname.casefold() == "localhost"
    try:
        is_loopback = is_loopback or ip_address(hostname).is_loopback
    except ValueError:
        pass

    if parsed.scheme != "https" and not is_loopback:
        raise ValueError("Remote Qdrant connections must use HTTPS")

    # Force validation of malformed ports; QdrantClient will handle defaults.
    if port is not None and not 1 <= port <= 65_535:
        raise ValueError("QDRANT_URL port is out of range")
    return value


def create_app_from_environment() -> FastAPI:
    """Build the API from configured OIDC, embedding, and Qdrant services.

    The default runtime uses dense retrieval. Deployments that have a separate
    persistent lexical index can instead call ``create_app`` with their chosen
    hybrid retriever and the same auth/policy components.
    """

    auth_settings = JWTSettings.from_environment()
    qdrant_url = os.getenv("QDRANT_URL", "").strip()
    if not qdrant_url:
        raise ValueError("QDRANT_URL must be set before starting the API")
    qdrant_url = validate_qdrant_url(qdrant_url)

    collection_name = os.getenv(
        "QDRANT_COLLECTION_NAME", "knowledgepilot_chunks"
    ).strip()
    if not collection_name:
        raise ValueError("QDRANT_COLLECTION_NAME cannot be empty")

    qdrant_client = QdrantClient(
        url=qdrant_url,
        api_key=os.getenv("QDRANT_API_KEY") or None,
    )
    try:
        if not qdrant_client.collection_exists(collection_name):
            raise ValueError(
                f"Qdrant collection {collection_name!r} does not exist; "
                "index tenant-scoped documents before starting the API"
            )
        encoder = SentenceTransformerEncoder(
            model_name=os.getenv(
                "EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5"
            ),
            device=os.getenv("EMBEDDING_DEVICE", "cpu"),
            query_instruction=DEFAULT_QUERY_INSTRUCTION,
        )
        vector_store = QdrantVectorStore(
            qdrant_client,
            collection_name=collection_name,
            vector_size=encoder.dimension,
        )
        vector_store.ensure_collection()
        retriever = DenseRetriever(encoder, vector_store)
        app = create_app(
            retriever,
            JWTAuthenticator(auth_settings),
            TenantOwnerDocumentPolicy(),
        )
        app.add_event_handler("shutdown", qdrant_client.close)
        return app
    except Exception:
        qdrant_client.close()
        raise