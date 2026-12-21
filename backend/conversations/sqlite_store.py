"""SQLite conversation store with tenant/owner scoped operations and retention."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from backend.conversations.schema import (
    ConversationDetail,
    ConversationMessage,
    ConversationRole,
    ConversationSummary,
)


class ConversationNotFoundError(LookupError):
    """Conversation does not exist in the authenticated tenant/owner scope."""


class ConversationLimitError(RuntimeError):
    """A configured conversation or message quota has been reached."""


class ConversationConflictError(RuntimeError):
    """Conversation changed while a turn was being generated."""


class IdempotencyConflictError(RuntimeError):
    """An idempotency key was reused for a different request."""


class IdempotencyInProgressError(RuntimeError):
    """A request with the same idempotency key is still being generated."""


class IdempotencyReservationLostError(RuntimeError):
    """The request no longer owns its reservation and cannot commit."""


@dataclass(frozen=True)
class IdempotentConversationTurn:
    """Persisted turn plus response metadata for safe request replay."""

    user_message: ConversationMessage
    assistant_message: ConversationMessage
    response_metadata: dict[str, object]
    replayed: bool


@dataclass(frozen=True)
class IdempotentTurnReservation:
    """Either an existing completed turn or a lease token for fresh work."""

    claim_token: str | None
    cached_turn: IdempotentConversationTurn | None = None


class ConversationStore(Protocol):
    """Storage boundary consumed by the authenticated API."""

    def create_conversation(
        self, tenant_id: str, owner_id: str, title: str = "New conversation"
    ) -> ConversationSummary:
        """Create a conversation owned by exactly one tenant and subject."""

    def list_conversations(
        self, tenant_id: str, owner_id: str, *, limit: int = 20, offset: int = 0
    ) -> list[ConversationSummary]:
        """List conversations for exactly one tenant and subject."""

    def get_conversation(
        self, tenant_id: str, owner_id: str, conversation_id: str
    ) -> ConversationDetail:
        """Return bounded history only when the caller owns the conversation."""

    def append_message(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        role: ConversationRole,
        content: str,
    ) -> ConversationMessage:
        """Append a message after validating conversation ownership."""

    def append_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        *,
        expected_message_count: int,
    ) -> tuple[ConversationMessage, ConversationMessage]:
        """Atomically append a user/assistant pair using optimistic concurrency."""

    def get_idempotent_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        idempotency_key: str,
        request_hash: str,
    ) -> IdempotentConversationTurn | None:
        """Load an earlier result when a key and normalized request match."""

    def reserve_idempotent_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        idempotency_key: str,
        request_hash: str,
        *,
        lease_seconds: int = 900,
    ) -> IdempotentTurnReservation:
        """Acquire a short lease, replay a completed turn, or reject in-flight work."""

    def release_idempotent_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        idempotency_key: str,
        claim_token: str,
    ) -> None:
        """Release a pending request after generation fails or the client disconnects."""

    def append_idempotent_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        *,
        expected_message_count: int,
        idempotency_key: str,
        request_hash: str,
        response_metadata: dict[str, object],
        claim_token: str | None = None,
    ) -> IdempotentConversationTurn:
        """Atomically append and cache the verified response for later retries."""

    def delete_conversation(
        self, tenant_id: str, owner_id: str, conversation_id: str
    ) -> bool:
        """Hard-delete a conversation only when the caller owns it."""


class SQLiteConversationStore:
    """Durable SQLite memory store with bounded history and inactivity expiry.

    Each instance serializes its own connection with a lock. SQLite's WAL,
    foreign-key constraints, busy timeout, and immediate write transactions
    protect access across multiple application processes using the same file.
    Every lookup/mutation includes both tenant and owner predicates.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        retention_days: int = 90,
        max_conversations_per_owner: int = 100,
        max_messages_per_conversation: int = 200,
        max_message_characters: int = 8_000,
        max_history_messages: int = 20,
        max_history_characters: int = 16_000,
    ) -> None:
        if not 1 <= retention_days <= 3_650:
            raise ValueError("retention_days must be between 1 and 3650")
        if max_conversations_per_owner < 1:
            raise ValueError("max_conversations_per_owner must be positive")
        if max_messages_per_conversation < 1:
            raise ValueError("max_messages_per_conversation must be positive")
        if not 1 <= max_message_characters <= 8_000:
            raise ValueError("max_message_characters must be between 1 and 8000")
        if max_history_messages < 1:
            raise ValueError("max_history_messages must be positive")
        if max_history_characters < max_message_characters:
            raise ValueError(
                "max_history_characters must fit at least one maximum-length message"
            )

        self.retention_days = retention_days
        self.max_conversations_per_owner = max_conversations_per_owner
        self.max_messages_per_conversation = max_messages_per_conversation
        self.max_message_characters = max_message_characters
        self.max_history_messages = max_history_messages
        self.max_history_characters = max_history_characters
        self._lock = threading.RLock()
        self._closed = False

        raw_path = str(database_path)
        if raw_path != ":memory:":
            path = Path(raw_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            raw_path = str(path)

        self.database_path = raw_path
        self._connection = sqlite3.connect(
            raw_path,
            timeout=5.0,
            check_same_thread=False,
            isolation_level=None,
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        if raw_path != ":memory:":
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA synchronous = NORMAL")
            try:
                Path(raw_path).chmod(0o600)
            except OSError:
                # Permission hardening is best-effort on filesystems that do
                # not implement POSIX mode bits; deployment must still protect
                # the database volume and its WAL files.
                pass
        self._initialize_schema()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    @staticmethod
    def _timestamp(value: datetime) -> str:
        return value.isoformat(timespec="microseconds")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Conversation store is closed")

    def _initialize_schema(self) -> None:
        with self._lock:
            self._ensure_open()
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    title TEXT NOT NULL CHECK(length(title) BETWEEN 1 AND 120),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_owner_updated
                ON conversations (tenant_id, owner_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL CHECK(sequence >= 1),
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL CHECK(length(content) BETWEEN 1 AND 8000),
                    created_at TEXT NOT NULL,
                    UNIQUE(conversation_id, sequence),
                    FOREIGN KEY(conversation_id)
                        REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_sequence
                ON conversation_messages (conversation_id, sequence);

                CREATE TABLE IF NOT EXISTS conversation_turn_idempotency (
                    conversation_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL
                        CHECK(length(idempotency_key) BETWEEN 1 AND 128),
                    request_hash TEXT NOT NULL CHECK(length(request_hash) = 64),
                    user_message_id TEXT NOT NULL,
                    assistant_message_id TEXT NOT NULL,
                    response_metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (conversation_id, idempotency_key),
                    FOREIGN KEY(conversation_id)
                        REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    FOREIGN KEY(user_message_id)
                        REFERENCES conversation_messages(message_id) ON DELETE CASCADE,
                    FOREIGN KEY(assistant_message_id)
                        REFERENCES conversation_messages(message_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS conversation_turn_reservations (
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL
                        CHECK(length(idempotency_key) BETWEEN 1 AND 128),
                    request_hash TEXT NOT NULL CHECK(length(request_hash) = 64),
                    claim_token TEXT NOT NULL,
                    lease_expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (
                        tenant_id, owner_id, conversation_id, idempotency_key
                    ),
                    FOREIGN KEY(conversation_id)
                        REFERENCES conversations(conversation_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_turn_reservations_lease
                ON conversation_turn_reservations (lease_expires_at);
                """
            )

    @staticmethod
    def _validate_idempotency_arguments(
        idempotency_key: str, request_hash: str
    ) -> None:
        if (
            not idempotency_key
            or len(idempotency_key) > 128
            or any(ord(character) < 33 or ord(character) > 126 for character in idempotency_key)
        ):
            raise ValueError("idempotency_key must be 1..128 visible ASCII characters")
        if (
            len(request_hash) != 64
            or any(character not in "0123456789abcdef" for character in request_hash)
        ):
            raise ValueError("request_hash must be a lowercase SHA-256 hex digest")

    @staticmethod
    def _message_from_row(row: sqlite3.Row, prefix: str) -> ConversationMessage:
        return ConversationMessage(
            message_id=row[f"{prefix}_message_id"],
            conversation_id=row[f"{prefix}_conversation_id"],
            sequence=row[f"{prefix}_sequence"],
            role=row[f"{prefix}_role"],
            content=row[f"{prefix}_content"],
            created_at=row[f"{prefix}_created_at"],
        )

    def _find_idempotent_turn_locked(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        idempotency_key: str,
    ) -> sqlite3.Row | None:
        return self._connection.execute(
            """
            SELECT
                i.request_hash,
                i.response_metadata,
                u.message_id AS user_message_id,
                u.conversation_id AS user_conversation_id,
                u.sequence AS user_sequence,
                u.role AS user_role,
                u.content AS user_content,
                u.created_at AS user_created_at,
                a.message_id AS assistant_message_id,
                a.conversation_id AS assistant_conversation_id,
                a.sequence AS assistant_sequence,
                a.role AS assistant_role,
                a.content AS assistant_content,
                a.created_at AS assistant_created_at
            FROM conversation_turn_idempotency i
            JOIN conversations c
                ON c.conversation_id = i.conversation_id
            JOIN conversation_messages u
                ON u.message_id = i.user_message_id
                AND u.conversation_id = c.conversation_id
                AND u.role = 'user'
            JOIN conversation_messages a
                ON a.message_id = i.assistant_message_id
                AND a.conversation_id = c.conversation_id
                AND a.role = 'assistant'
            WHERE i.conversation_id = ?
                AND i.idempotency_key = ?
                AND c.tenant_id = ?
                AND c.owner_id = ?
            """,
            (conversation_id, idempotency_key, tenant_id, owner_id),
        ).fetchone()

    def _idempotent_turn_from_row(
        self, row: sqlite3.Row, request_hash: str
    ) -> IdempotentConversationTurn:
        if row["request_hash"] != request_hash:
            raise IdempotencyConflictError(
                "Idempotency key was already used with different request parameters"
            )
        try:
            metadata = json.loads(row["response_metadata"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Stored idempotent response metadata is invalid") from exc
        if not isinstance(metadata, dict):
            raise TypeError("Stored idempotent response metadata must be an object")
        return IdempotentConversationTurn(
            user_message=self._message_from_row(row, "user"),
            assistant_message=self._message_from_row(row, "assistant"),
            response_metadata=metadata,
            replayed=True,
        )

    def get_idempotent_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        idempotency_key: str,
        request_hash: str,
    ) -> IdempotentConversationTurn | None:
        """Return a prior turn only inside the authenticated owner scope."""

        self._validate_idempotency_arguments(idempotency_key, request_hash)
        with self._lock:
            self._begin()
            try:
                self._delete_expired_locked(self._now())
                row = self._find_idempotent_turn_locked(
                    tenant_id, owner_id, conversation_id, idempotency_key
                )
                result = (
                    None
                    if row is None
                    else self._idempotent_turn_from_row(row, request_hash)
                )
                self._connection.commit()
                return result
            except Exception:
                self._connection.rollback()
                raise

    def reserve_idempotent_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        idempotency_key: str,
        request_hash: str,
        *,
        lease_seconds: int = 900,
    ) -> IdempotentTurnReservation:
        """Prevent parallel generation for one key and replay completed turns."""

        self._validate_idempotency_arguments(idempotency_key, request_hash)
        if not 30 <= lease_seconds <= 3_600:
            raise ValueError("lease_seconds must be between 30 and 3600")

        with self._lock:
            self._begin()
            try:
                now = self._now()
                self._delete_expired_locked(now)
                conversation = self._connection.execute(
                    """
                    SELECT conversation_id FROM conversations
                    WHERE conversation_id = ? AND tenant_id = ? AND owner_id = ?
                    """,
                    (conversation_id, tenant_id, owner_id),
                ).fetchone()
                if conversation is None:
                    self._connection.commit()
                    raise ConversationNotFoundError("Conversation not found")

                prior = self._find_idempotent_turn_locked(
                    tenant_id, owner_id, conversation_id, idempotency_key
                )
                if prior is not None:
                    cached = self._idempotent_turn_from_row(prior, request_hash)
                    self._connection.commit()
                    return IdempotentTurnReservation(
                        claim_token=None,
                        cached_turn=cached,
                    )

                existing = self._connection.execute(
                    """
                    SELECT request_hash, lease_expires_at
                    FROM conversation_turn_reservations
                    WHERE tenant_id = ? AND owner_id = ? AND conversation_id = ?
                        AND idempotency_key = ?
                    """,
                    (tenant_id, owner_id, conversation_id, idempotency_key),
                ).fetchone()
                timestamp = self._timestamp(now)
                if existing is not None:
                    if existing["request_hash"] != request_hash:
                        self._connection.commit()
                        raise IdempotencyConflictError(
                            "Idempotency key was already used with different request parameters"
                        )
                    if existing["lease_expires_at"] > timestamp:
                        self._connection.commit()
                        raise IdempotencyInProgressError(
                            "A request with this Idempotency-Key is already in progress"
                        )

                claim_token = str(uuid.uuid4())
                lease_expires_at = self._timestamp(
                    now + timedelta(seconds=lease_seconds)
                )
                if existing is None:
                    self._connection.execute(
                        """
                        INSERT INTO conversation_turn_reservations (
                            tenant_id, owner_id, conversation_id, idempotency_key,
                            request_hash, claim_token, lease_expires_at,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            tenant_id,
                            owner_id,
                            conversation_id,
                            idempotency_key,
                            request_hash,
                            claim_token,
                            lease_expires_at,
                            timestamp,
                            timestamp,
                        ),
                    )
                else:
                    self._connection.execute(
                        """
                        UPDATE conversation_turn_reservations
                        SET claim_token = ?, lease_expires_at = ?, updated_at = ?
                        WHERE tenant_id = ? AND owner_id = ? AND conversation_id = ?
                            AND idempotency_key = ? AND request_hash = ?
                        """,
                        (
                            claim_token,
                            lease_expires_at,
                            timestamp,
                            tenant_id,
                            owner_id,
                            conversation_id,
                            idempotency_key,
                            request_hash,
                        ),
                    )
                self._connection.commit()
                return IdempotentTurnReservation(claim_token=claim_token)
            except Exception:
                self._connection.rollback()
                raise

    def release_idempotent_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        idempotency_key: str,
        claim_token: str,
    ) -> None:
        """Release only the pending reservation still owned by this request."""

        with self._lock:
            self._begin()
            try:
                self._connection.execute(
                    """
                    DELETE FROM conversation_turn_reservations
                    WHERE tenant_id = ? AND owner_id = ? AND conversation_id = ?
                        AND idempotency_key = ? AND claim_token = ?
                    """,
                    (
                        tenant_id,
                        owner_id,
                        conversation_id,
                        idempotency_key,
                        claim_token,
                    ),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def append_idempotent_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        *,
        expected_message_count: int,
        idempotency_key: str,
        request_hash: str,
        response_metadata: dict[str, object],
        claim_token: str | None = None,
    ) -> IdempotentConversationTurn:
        """Append a completed turn and its replay payload in one transaction.

        If two matching requests race after generation, the first transaction
        owns the append. The second receives the first result rather than
        creating another user/assistant pair.
        """

        self._validate_idempotency_arguments(idempotency_key, request_hash)
        if claim_token is not None and not claim_token:
            raise ValueError("claim_token is required when supplied")
        if not isinstance(response_metadata, dict):
            raise TypeError("response_metadata must be an object")
        try:
            response_json = json.dumps(
                response_metadata,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("response_metadata must contain JSON-safe values") from exc

        user_content = user_content.strip()
        assistant_content = assistant_content.strip()
        for label, content in (
            ("user_content", user_content),
            ("assistant_content", assistant_content),
        ):
            if not content or len(content) > self.max_message_characters:
                raise ValueError(
                    f"{label} must contain between 1 and "
                    f"{self.max_message_characters} characters"
                )
        if expected_message_count < 0:
            raise ValueError("expected_message_count cannot be negative")

        with self._lock:
            self._begin()
            try:
                now = self._now()
                self._delete_expired_locked(now)
                prior = self._find_idempotent_turn_locked(
                    tenant_id, owner_id, conversation_id, idempotency_key
                )
                if prior is not None:
                    replay = self._idempotent_turn_from_row(prior, request_hash)
                    self._connection.commit()
                    return replay

                reservation = self._connection.execute(
                    """
                    SELECT claim_token, request_hash, lease_expires_at
                    FROM conversation_turn_reservations
                    WHERE tenant_id = ? AND owner_id = ? AND conversation_id = ?
                        AND idempotency_key = ?
                    """,
                    (tenant_id, owner_id, conversation_id, idempotency_key),
                ).fetchone()
                if (
                    reservation is None
                    or reservation["claim_token"] != claim_token
                    or reservation["request_hash"] != request_hash
                    or reservation["lease_expires_at"] <= self._timestamp(now)
                ):
                    raise IdempotencyReservationLostError(
                        "This request no longer owns its idempotency reservation"
                    )

                conversation = self._connection.execute(
                    """
                    SELECT conversation_id FROM conversations
                    WHERE conversation_id = ? AND tenant_id = ? AND owner_id = ?
                    """,
                    (conversation_id, tenant_id, owner_id),
                ).fetchone()
                if conversation is None:
                    self._connection.commit()
                    raise ConversationNotFoundError("Conversation not found")

                current_count = self._connection.execute(
                    "SELECT COUNT(*) FROM conversation_messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()[0]
                if current_count != expected_message_count:
                    self._connection.commit()
                    raise ConversationConflictError(
                        "Conversation changed while the answer was being generated"
                    )
                if current_count + 2 > self.max_messages_per_conversation:
                    self._connection.commit()
                    raise ConversationLimitError(
                        "Maximum messages per conversation reached"
                    )

                timestamp = self._timestamp(now)
                user_id = str(uuid.uuid4())
                assistant_id = str(uuid.uuid4())
                self._connection.executemany(
                    """
                    INSERT INTO conversation_messages (
                        message_id, conversation_id, sequence, role, content, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (user_id, conversation_id, current_count + 1, "user", user_content, timestamp),
                        (assistant_id, conversation_id, current_count + 2, "assistant", assistant_content, timestamp),
                    ],
                )
                self._connection.execute(
                    """
                    UPDATE conversations
                    SET updated_at = ?, expires_at = ?
                    WHERE conversation_id = ? AND tenant_id = ? AND owner_id = ?
                    """,
                    (
                        timestamp,
                        self._timestamp(now + timedelta(days=self.retention_days)),
                        conversation_id,
                        tenant_id,
                        owner_id,
                    ),
                )
                self._connection.execute(
                    """
                    INSERT INTO conversation_turn_idempotency (
                        conversation_id, idempotency_key, request_hash,
                        user_message_id, assistant_message_id, response_metadata,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conversation_id,
                        idempotency_key,
                        request_hash,
                        user_id,
                        assistant_id,
                        response_json,
                        timestamp,
                    ),
                )
                deleted = self._connection.execute(
                    """
                    DELETE FROM conversation_turn_reservations
                    WHERE tenant_id = ? AND owner_id = ? AND conversation_id = ?
                        AND idempotency_key = ? AND claim_token = ?
                    """,
                    (
                        tenant_id,
                        owner_id,
                        conversation_id,
                        idempotency_key,
                        claim_token,
                    ),
                )
                if deleted.rowcount != 1:
                    raise IdempotencyReservationLostError(
                        "This request lost its idempotency reservation before commit"
                    )
                self._connection.commit()
                return IdempotentConversationTurn(
                    user_message=ConversationMessage(
                        message_id=user_id,
                        conversation_id=conversation_id,
                        sequence=current_count + 1,
                        role="user",
                        content=user_content,
                        created_at=timestamp,
                    ),
                    assistant_message=ConversationMessage(
                        message_id=assistant_id,
                        conversation_id=conversation_id,
                        sequence=current_count + 2,
                        role="assistant",
                        content=assistant_content,
                        created_at=timestamp,
                    ),
                    response_metadata=response_metadata,
                    replayed=False,
                )
            except Exception:
                self._connection.rollback()
                raise

    def _begin(self) -> None:
        self._ensure_open()
        self._connection.execute("BEGIN IMMEDIATE")

    def _delete_expired_locked(self, now: datetime) -> int:
        cursor = self._connection.execute(
            "DELETE FROM conversations WHERE expires_at <= ?",
            (self._timestamp(now),),
        )
        self._connection.execute(
            "DELETE FROM conversation_turn_reservations WHERE lease_expires_at <= ?",
            (self._timestamp(now),),
        )
        return cursor.rowcount

    def cleanup_expired(self) -> int:
        """Delete expired conversations and all their messages; return count."""

        with self._lock:
            self._begin()
            try:
                deleted = self._delete_expired_locked(self._now())
                self._connection.commit()
                return deleted
            except Exception:
                self._connection.rollback()
                raise

    def append_turn(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        *,
        expected_message_count: int,
    ) -> tuple[ConversationMessage, ConversationMessage]:
        """Persist a complete turn or nothing; reject concurrent stale turns.

        The model is called before this method. If generation or verification
        fails, no messages are written. The expected count prevents two turns
        generated from the same history snapshot from being committed out of
        order or silently overwriting one another.
        """

        user_content = user_content.strip()
        assistant_content = assistant_content.strip()
        for label, content in (
            ("user_content", user_content),
            ("assistant_content", assistant_content),
        ):
            if not content or len(content) > self.max_message_characters:
                raise ValueError(
                    f"{label} must contain between 1 and "
                    f"{self.max_message_characters} characters"
                )
        if expected_message_count < 0:
            raise ValueError("expected_message_count cannot be negative")

        with self._lock:
            self._begin()
            try:
                now = self._now()
                self._delete_expired_locked(now)
                conversation = self._connection.execute(
                    """
                    SELECT conversation_id FROM conversations
                    WHERE conversation_id = ? AND tenant_id = ? AND owner_id = ?
                    """,
                    (conversation_id, tenant_id, owner_id),
                ).fetchone()
                if conversation is None:
                    self._connection.commit()
                    raise ConversationNotFoundError("Conversation not found")

                current_count = self._connection.execute(
                    """
                    SELECT COUNT(*) FROM conversation_messages
                    WHERE conversation_id = ?
                    """,
                    (conversation_id,),
                ).fetchone()[0]
                if current_count != expected_message_count:
                    self._connection.commit()
                    raise ConversationConflictError(
                        "Conversation changed while the answer was being generated"
                    )
                if current_count + 2 > self.max_messages_per_conversation:
                    self._connection.commit()
                    raise ConversationLimitError(
                        "Maximum messages per conversation reached"
                    )

                timestamp = self._timestamp(now)
                user_id = str(uuid.uuid4())
                assistant_id = str(uuid.uuid4())
                self._connection.executemany(
                    """
                    INSERT INTO conversation_messages (
                        message_id, conversation_id, sequence, role, content, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            user_id,
                            conversation_id,
                            current_count + 1,
                            "user",
                            user_content,
                            timestamp,
                        ),
                        (
                            assistant_id,
                            conversation_id,
                            current_count + 2,
                            "assistant",
                            assistant_content,
                            timestamp,
                        ),
                    ],
                )
                self._connection.execute(
                    """
                    UPDATE conversations
                    SET updated_at = ?, expires_at = ?
                    WHERE conversation_id = ? AND tenant_id = ? AND owner_id = ?
                    """,
                    (
                        timestamp,
                        self._timestamp(now + timedelta(days=self.retention_days)),
                        conversation_id,
                        tenant_id,
                        owner_id,
                    ),
                )
                self._connection.commit()
                return (
                    ConversationMessage(
                        message_id=user_id,
                        conversation_id=conversation_id,
                        sequence=current_count + 1,
                        role="user",
                        content=user_content,
                        created_at=timestamp,
                    ),
                    ConversationMessage(
                        message_id=assistant_id,
                        conversation_id=conversation_id,
                        sequence=current_count + 2,
                        role="assistant",
                        content=assistant_content,
                        created_at=timestamp,
                    ),
                )
            except Exception:
                self._connection.rollback()
                raise

    def _summary(self, row: sqlite3.Row) -> ConversationSummary:
        return ConversationSummary(
            conversation_id=row["conversation_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
            message_count=row["message_count"],
        )

    def create_conversation(
        self,
        tenant_id: str,
        owner_id: str,
        title: str = "New conversation",
    ) -> ConversationSummary:
        title = title.strip()
        if not title or len(title) > 120:
            raise ValueError("title must contain between 1 and 120 characters")
        if not tenant_id.strip() or not owner_id.strip():
            raise ValueError("tenant_id and owner_id are required")

        with self._lock:
            self._begin()
            try:
                now = self._now()
                self._delete_expired_locked(now)
                count = self._connection.execute(
                    """
                    SELECT COUNT(*) FROM conversations
                    WHERE tenant_id = ? AND owner_id = ?
                    """,
                    (tenant_id, owner_id),
                ).fetchone()[0]
                if count >= self.max_conversations_per_owner:
                    self._connection.commit()
                    raise ConversationLimitError(
                        "Maximum active conversations per owner reached"
                    )

                conversation_id = str(uuid.uuid4())
                timestamp = self._timestamp(now)
                expires_at = self._timestamp(
                    now + timedelta(days=self.retention_days)
                )
                self._connection.execute(
                    """
                    INSERT INTO conversations (
                        conversation_id, tenant_id, owner_id, title,
                        created_at, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conversation_id,
                        tenant_id,
                        owner_id,
                        title,
                        timestamp,
                        timestamp,
                        expires_at,
                    ),
                )
                row = self._connection.execute(
                    """
                    SELECT c.*, 0 AS message_count FROM conversations c
                    WHERE c.conversation_id = ? AND c.tenant_id = ? AND c.owner_id = ?
                    """,
                    (conversation_id, tenant_id, owner_id),
                ).fetchone()
                self._connection.commit()
                return self._summary(row)
            except Exception:
                self._connection.rollback()
                raise

    def list_conversations(
        self,
        tenant_id: str,
        owner_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> list[ConversationSummary]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset cannot be negative")

        with self._lock:
            self._begin()
            try:
                self._delete_expired_locked(self._now())
                rows = self._connection.execute(
                    """
                    SELECT c.*, COUNT(m.message_id) AS message_count
                    FROM conversations c
                    LEFT JOIN conversation_messages m
                        ON m.conversation_id = c.conversation_id
                    WHERE c.tenant_id = ? AND c.owner_id = ?
                    GROUP BY c.conversation_id
                    ORDER BY c.updated_at DESC, c.conversation_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (tenant_id, owner_id, limit, offset),
                ).fetchall()
                result = [self._summary(row) for row in rows]
                self._connection.commit()
                return result
            except Exception:
                self._connection.rollback()
                raise

    def get_conversation(
        self, tenant_id: str, owner_id: str, conversation_id: str
    ) -> ConversationDetail:
        with self._lock:
            self._begin()
            try:
                self._delete_expired_locked(self._now())
                row = self._connection.execute(
                    """
                    SELECT c.*, COUNT(m.message_id) AS message_count
                    FROM conversations c
                    LEFT JOIN conversation_messages m
                        ON m.conversation_id = c.conversation_id
                    WHERE c.conversation_id = ? AND c.tenant_id = ? AND c.owner_id = ?
                    GROUP BY c.conversation_id
                    """,
                    (conversation_id, tenant_id, owner_id),
                ).fetchone()
                if row is None:
                    self._connection.commit()
                    raise ConversationNotFoundError("Conversation not found")

                message_rows = self._connection.execute(
                    """
                    SELECT * FROM conversation_messages
                    WHERE conversation_id = ?
                    ORDER BY sequence DESC
                    LIMIT ?
                    """,
                    (conversation_id, self.max_history_messages),
                ).fetchall()

                selected: list[sqlite3.Row] = []
                characters = 0
                for message_row in message_rows:
                    content_length = len(message_row["content"])
                    if (
                        selected
                        and characters + content_length > self.max_history_characters
                    ):
                        break
                    selected.append(message_row)
                    characters += content_length

                selected.reverse()
                messages = [
                    ConversationMessage(
                        message_id=message_row["message_id"],
                        conversation_id=message_row["conversation_id"],
                        sequence=message_row["sequence"],
                        role=message_row["role"],
                        content=message_row["content"],
                        created_at=message_row["created_at"],
                    )
                    for message_row in selected
                ]
                summary = self._summary(row)
                detail = ConversationDetail(
                    conversation=summary,
                    messages=messages,
                    history_truncated=len(messages) < summary.message_count,
                )
                self._connection.commit()
                return detail
            except Exception:
                self._connection.rollback()
                raise

    def append_message(
        self,
        tenant_id: str,
        owner_id: str,
        conversation_id: str,
        role: ConversationRole,
        content: str,
    ) -> ConversationMessage:
        content = content.strip()
        if not content or len(content) > self.max_message_characters:
            raise ValueError(
                "content must contain between 1 and "
                f"{self.max_message_characters} characters"
            )
        if role not in ("user", "assistant"):
            raise ValueError("role must be user or assistant")

        with self._lock:
            self._begin()
            try:
                now = self._now()
                self._delete_expired_locked(now)
                conversation = self._connection.execute(
                    """
                    SELECT conversation_id FROM conversations
                    WHERE conversation_id = ? AND tenant_id = ? AND owner_id = ?
                    """,
                    (conversation_id, tenant_id, owner_id),
                ).fetchone()
                if conversation is None:
                    self._connection.commit()
                    raise ConversationNotFoundError("Conversation not found")

                count = self._connection.execute(
                    """
                    SELECT COUNT(*) FROM conversation_messages
                    WHERE conversation_id = ?
                    """,
                    (conversation_id,),
                ).fetchone()[0]
                if count >= self.max_messages_per_conversation:
                    self._connection.commit()
                    raise ConversationLimitError(
                        "Maximum messages per conversation reached"
                    )

                sequence = count + 1
                message_id = str(uuid.uuid4())
                timestamp = self._timestamp(now)
                self._connection.execute(
                    """
                    INSERT INTO conversation_messages (
                        message_id, conversation_id, sequence, role, content, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (message_id, conversation_id, sequence, role, content, timestamp),
                )
                self._connection.execute(
                    """
                    UPDATE conversations
                    SET updated_at = ?, expires_at = ?
                    WHERE conversation_id = ? AND tenant_id = ? AND owner_id = ?
                    """,
                    (
                        timestamp,
                        self._timestamp(now + timedelta(days=self.retention_days)),
                        conversation_id,
                        tenant_id,
                        owner_id,
                    ),
                )
                self._connection.commit()
                return ConversationMessage(
                    message_id=message_id,
                    conversation_id=conversation_id,
                    sequence=sequence,
                    role=role,
                    content=content,
                    created_at=timestamp,
                )
            except Exception:
                self._connection.rollback()
                raise

    def delete_conversation(
        self, tenant_id: str, owner_id: str, conversation_id: str
    ) -> bool:
        with self._lock:
            self._begin()
            try:
                self._delete_expired_locked(self._now())
                cursor = self._connection.execute(
                    """
                    DELETE FROM conversations
                    WHERE conversation_id = ? AND tenant_id = ? AND owner_id = ?
                    """,
                    (conversation_id, tenant_id, owner_id),
                )
                self._connection.commit()
                return cursor.rowcount == 1
            except Exception:
                self._connection.rollback()
                raise

    def close(self) -> None:
        """Close the underlying SQLite connection."""

        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True