"""Environment-backed runtime composition for the HTTP API."""

from __future__ import annotations

import os
from ipaddress import ip_address
from urllib.parse import urlsplit

from fastapi import FastAPI
from qdrant_client import QdrantClient

from backend.api.app import create_app
from backend.api.audit import SQLiteUploadAuditStore
from backend.api.ingestion import DocumentIngestionService
from backend.api.scope import TenantOwnerDocumentPolicy
from backend.api.security import JWTAuthenticator, JWTSettings
from backend.conversations import SQLiteConversationStore
from backend.generation import (
    AnswerGenerationService,
    LLMClaimEvidenceVerifier,
    LLMQuestionEvidenceVerifier,
)
from backend.generation.providers.groq import GroqChatCompletionProvider
from backend.ingestion.embedding import (
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
)
from backend.retrieval import DenseRetriever
from backend.vectorstore import QdrantVectorStore


def validate_qdrant_url(value: str, *, api_key: str | None = None) -> str:
    """Require HTTPS and an API key for remote Qdrant; allow loopback development."""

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
    if not is_loopback and not (api_key or "").strip():
        raise ValueError("QDRANT_API_KEY must be set for remote Qdrant connections")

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
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    qdrant_url = validate_qdrant_url(qdrant_url, api_key=qdrant_api_key)

    collection_name = os.getenv(
        "QDRANT_COLLECTION_NAME", "knowledgepilot_chunks"
    ).strip()
    if not collection_name:
        raise ValueError("QDRANT_COLLECTION_NAME cannot be empty")

    qdrant_client = QdrantClient(
        url=qdrant_url,
        api_key=qdrant_api_key,
    )
    conversation_store: SQLiteConversationStore | None = None
    upload_audit_store: SQLiteUploadAuditStore | None = None
    answer_provider: GroqChatCompletionProvider | None = None
    verifier_provider: GroqChatCompletionProvider | None = None
    try:
        upload_audit_store = SQLiteUploadAuditStore(
            os.getenv("UPLOAD_AUDIT_DB_PATH", "data/audit/upload_audit.sqlite3"),
            retention_days=int(os.getenv("UPLOAD_AUDIT_RETENTION_DAYS", "365")),
        )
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
        document_ingestion_service = DocumentIngestionService(
            encoder,
            vector_store,
            max_upload_bytes=int(os.getenv("DOCUMENT_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
            max_document_pages=int(os.getenv("DOCUMENT_MAX_PAGES", "250")),
            max_chunks=int(os.getenv("DOCUMENT_MAX_CHUNKS", "500")),
            max_extracted_characters=int(
                os.getenv("DOCUMENT_MAX_EXTRACTED_CHARACTERS", "2000000")
            ),
            parser_timeout_seconds=int(os.getenv("DOCUMENT_PARSER_TIMEOUT_SECONDS", "30")),
            parser_memory_mb=int(os.getenv("DOCUMENT_PARSER_MEMORY_MB", "1536")),
            parser_cpu_seconds=int(os.getenv("DOCUMENT_PARSER_CPU_SECONDS", "25")),
            parser_max_output_bytes=int(
                os.getenv("DOCUMENT_PARSER_MAX_OUTPUT_BYTES", str(32 * 1024 * 1024))
            ),
        )
        conversation_store = SQLiteConversationStore(
            os.getenv("CONVERSATION_DB_PATH", "data/conversations.sqlite3"),
            retention_days=int(os.getenv("CONVERSATION_RETENTION_DAYS", "90")),
            max_conversations_per_owner=int(
                os.getenv("CONVERSATION_MAX_PER_OWNER", "100")
            ),
            max_messages_per_conversation=int(
                os.getenv("CONVERSATION_MAX_MESSAGES", "200")
            ),
            max_message_characters=int(
                os.getenv("CONVERSATION_MAX_MESSAGE_CHARACTERS", "8000")
            ),
            max_history_messages=int(
                os.getenv("CONVERSATION_HISTORY_MAX_MESSAGES", "20")
            ),
            max_history_characters=int(
                os.getenv("CONVERSATION_HISTORY_MAX_CHARACTERS", "16000")
            ),
        )
        conversation_store.cleanup_expired()
        answer_service = None
        if os.getenv("GROQ_API_KEY", "").strip():
            answer_provider = GroqChatCompletionProvider()
            verifier_provider = GroqChatCompletionProvider(
                model=os.getenv("GROQ_VERIFIER_MODEL")
                or os.getenv("GROQ_MODEL")
            )
            answer_service = AnswerGenerationService(
                retriever,
                answer_provider,
                claim_verifier=LLMClaimEvidenceVerifier(verifier_provider),
                question_evidence_verifier=LLMQuestionEvidenceVerifier(
                    verifier_provider
                ),
            )
        app = create_app(
            retriever,
            JWTAuthenticator(auth_settings),
            TenantOwnerDocumentPolicy(),
            conversation_store,
            answer_service,
            document_ingestion_service,
            upload_rate_limit=int(os.getenv("DOCUMENT_UPLOADS_PER_HOUR", "10")),
            api_rate_limit=int(os.getenv("API_REQUESTS_PER_MINUTE", "300")),
            upload_audit_store=upload_audit_store,
        )
        app.add_event_handler("shutdown", qdrant_client.close)
        app.add_event_handler("shutdown", conversation_store.close)
        app.add_event_handler("shutdown", upload_audit_store.close)
        if answer_provider is not None:
            app.add_event_handler("shutdown", answer_provider.close)
        if verifier_provider is not None:
            app.add_event_handler("shutdown", verifier_provider.close)
        return app
    except Exception:
        if answer_provider is not None:
            answer_provider.close()
        if verifier_provider is not None:
            verifier_provider.close()
        if conversation_store is not None:
            conversation_store.close()
        if upload_audit_store is not None:
            upload_audit_store.close()
        qdrant_client.close()
        raise