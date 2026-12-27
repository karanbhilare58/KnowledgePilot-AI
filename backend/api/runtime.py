"""Environment-backed runtime composition for the HTTP API."""

from __future__ import annotations

import json
import math
import os
from ipaddress import ip_address
from urllib.parse import urlsplit

from fastapi import FastAPI
from qdrant_client import QdrantClient

from backend.api.app import create_app
from backend.api.audit import SQLiteUploadAuditStore
from backend.api.ingestion import DocumentIngestionService
from backend.api.pii_audit_forwarder import (
    HttpPiiAuditSink,
    PiiAuditOutboxForwarder,
)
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
from backend.security.nemo_guardrails import (
    LayeredPromptSecurityScanner,
    NemoGuardrailsClient,
    NemoGuardrailsScanner,
)
from backend.security.pii_dlp import PiiDlpClient
from backend.security.pii_policy import PiiPolicyConfig, PiiPolicyEngine
from backend.security.prompt_injection import PromptInjectionScanner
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


def _environment_flag(name: str, *, default: bool = False) -> bool:
    """Parse an explicit true/false environment switch; reject ambiguous values."""

    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def _build_pii_policy_engine() -> tuple[PiiDlpClient | None, PiiPolicyEngine | None]:
    """Create the isolated PII worker only when an operator enables the feature."""

    if not _environment_flag("PII_DLP_ENABLED"):
        return None, None
    raw_actions = os.getenv("PII_DLP_SURFACE_ACTIONS", "{}").strip() or "{}"
    try:
        surface_actions = json.loads(raw_actions)
    except json.JSONDecodeError as exc:
        raise ValueError("PII_DLP_SURFACE_ACTIONS must be valid JSON") from exc
    if not isinstance(surface_actions, dict):
        raise TypeError("PII_DLP_SURFACE_ACTIONS must be a JSON object")
    config = PiiPolicyConfig(
        default_action=os.getenv("PII_DLP_DEFAULT_ACTION", "block").strip(),
        surface_actions=surface_actions,
    )
    client = PiiDlpClient(
        startup_timeout_seconds=float(os.getenv("PII_DLP_STARTUP_TIMEOUT_SECONDS", "90")),
        request_timeout_seconds=float(os.getenv("PII_DLP_REQUEST_TIMEOUT_SECONDS", "30")),
    )
    return client, PiiPolicyEngine(client, config)


def _build_pii_audit_forwarder(
    audit_store: SQLiteUploadAuditStore,
) -> PiiAuditOutboxForwarder | None:
    """Build optional HTTPS SIEM forwarding from the durable local outbox."""

    endpoint = os.getenv("PII_AUDIT_FORWARD_URL", "").strip()
    bearer_token = os.getenv("PII_AUDIT_FORWARD_BEARER_TOKEN", "").strip()
    if not endpoint:
        if bearer_token:
            raise ValueError(
                "PII_AUDIT_FORWARD_URL is required when a forward token is set"
            )
        return None
    if not bearer_token:
        raise ValueError(
            "PII_AUDIT_FORWARD_BEARER_TOKEN is required when forwarding is enabled"
        )
    timeout_seconds = float(os.getenv("PII_AUDIT_FORWARD_TIMEOUT_SECONDS", "5"))
    poll_interval_seconds = float(os.getenv("PII_AUDIT_FORWARD_POLL_SECONDS", "2"))
    batch_size = int(os.getenv("PII_AUDIT_FORWARD_BATCH_SIZE", "25"))
    lease_seconds = int(os.getenv("PII_AUDIT_FORWARD_LEASE_SECONDS", "180"))
    max_attempts = int(os.getenv("PII_AUDIT_FORWARD_MAX_ATTEMPTS", "8"))

    if not 0.1 <= timeout_seconds <= 60:
        raise ValueError("PII_AUDIT_FORWARD_TIMEOUT_SECONDS must be between 0.1 and 60")
    if not 0.1 <= poll_interval_seconds <= 300:
        raise ValueError("PII_AUDIT_FORWARD_POLL_SECONDS must be between 0.1 and 300")
    if not 1 <= batch_size <= 500:
        raise ValueError("PII_AUDIT_FORWARD_BATCH_SIZE must be between 1 and 500")
    if not 1 <= max_attempts <= 100:
        raise ValueError("PII_AUDIT_FORWARD_MAX_ATTEMPTS must be between 1 and 100")

    # One worker sends events serially, so the lease must cover a full batch
    # at the configured per-request timeout plus a small scheduling margin.
    minimum_lease_seconds = math.ceil(timeout_seconds * batch_size) + 5
    if not minimum_lease_seconds <= lease_seconds <= 3_600:
        raise ValueError(
            "PII_AUDIT_FORWARD_LEASE_SECONDS must be between "
            f"{minimum_lease_seconds} and 3600 for the configured timeout and batch size"
        )

    sink = HttpPiiAuditSink(
        endpoint,
        bearer_token,
        timeout_seconds=timeout_seconds,
    )
    try:
        return PiiAuditOutboxForwarder(
            audit_store,
            sink,
            poll_interval_seconds=poll_interval_seconds,
            batch_size=batch_size,
            lease_seconds=lease_seconds,
            max_attempts=max_attempts,
        )
    except Exception:
        sink.close()
        raise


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
    pii_client: PiiDlpClient | None = None
    nemo_client: NemoGuardrailsClient | None = None
    pii_audit_forwarder: PiiAuditOutboxForwarder | None = None
    try:
        pii_client, pii_policy_engine = _build_pii_policy_engine()
        guardrails_enabled = _environment_flag("NEMO_GUARDRAILS_ENABLED")
        upload_audit_store = SQLiteUploadAuditStore(
            os.getenv("UPLOAD_AUDIT_DB_PATH", "data/audit/upload_audit.sqlite3"),
            retention_days=int(os.getenv("UPLOAD_AUDIT_RETENTION_DAYS", "365")),
        )
        pii_audit_forwarder = _build_pii_audit_forwarder(upload_audit_store)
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
            pii_policy_engine=pii_policy_engine,
            pii_alert_audit_store=upload_audit_store,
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
            prompt_security_scanner = PromptInjectionScanner()
            if guardrails_enabled:
                nemo_client = NemoGuardrailsClient(
                    startup_timeout_seconds=float(
                        os.getenv("NEMO_GUARDRAILS_STARTUP_TIMEOUT_SECONDS", "60")
                    ),
                    request_timeout_seconds=float(
                        os.getenv("NEMO_GUARDRAILS_REQUEST_TIMEOUT_SECONDS", "15")
                    ),
                )
                prompt_security_scanner = LayeredPromptSecurityScanner(
                    prompt_security_scanner,
                    NemoGuardrailsScanner(nemo_client),
                )
            answer_service = AnswerGenerationService(
                retriever,
                answer_provider,
                claim_verifier=LLMClaimEvidenceVerifier(verifier_provider),
                question_evidence_verifier=LLMQuestionEvidenceVerifier(
                    verifier_provider
                ),
                prompt_security_scanner=prompt_security_scanner,
                pii_policy_engine=pii_policy_engine,
            )
        elif guardrails_enabled:
            raise ValueError(
                "NEMO_GUARDRAILS_ENABLED requires GROQ_API_KEY and answer generation"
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
            pii_audit_forwarding_enabled=pii_audit_forwarder is not None,
        )
        app.add_event_handler("shutdown", qdrant_client.close)
        app.add_event_handler("shutdown", conversation_store.close)
        if pii_audit_forwarder is not None:
            app.add_event_handler("startup", pii_audit_forwarder.start)

        def shutdown_audit_resources() -> None:
            # Never close SQLite while an in-flight forwarding thread may still
            # be using it. A worker that exceeds the bounded join is left for
            # process teardown; stop() emits a critical operational log.
            if pii_audit_forwarder is None or pii_audit_forwarder.stop():
                upload_audit_store.close()

        app.add_event_handler("shutdown", shutdown_audit_resources)
        if answer_provider is not None:
            app.add_event_handler("shutdown", answer_provider.close)
        if verifier_provider is not None:
            app.add_event_handler("shutdown", verifier_provider.close)
        if nemo_client is not None:
            app.add_event_handler("shutdown", nemo_client.close)
        if pii_client is not None:
            app.add_event_handler("shutdown", pii_client.close)
        return app
    except Exception:
        forwarder_stopped = pii_audit_forwarder is None
        if pii_audit_forwarder is not None:
            try:
                forwarder_stopped = pii_audit_forwarder.stop()
            except Exception:  # noqa: BLE001 - preserve the original startup failure
                forwarder_stopped = False
        if nemo_client is not None:
            nemo_client.close()
        if pii_client is not None:
            pii_client.close()
        if answer_provider is not None:
            answer_provider.close()
        if verifier_provider is not None:
            verifier_provider.close()
        if conversation_store is not None:
            conversation_store.close()
        if upload_audit_store is not None and forwarder_stopped:
            upload_audit_store.close()
        qdrant_client.close()
        raise
