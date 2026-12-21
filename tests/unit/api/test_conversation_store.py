import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from backend.conversations import (
    ConversationConflictError,
    ConversationLimitError,
    ConversationNotFoundError,
    IdempotencyConflictError,
    IdempotencyInProgressError,
    IdempotencyReservationLostError,
    SQLiteConversationStore,
)


def test_conversations_persist_across_store_restarts(tmp_path):
    database = tmp_path / "conversation-memory.sqlite3"
    first_store = SQLiteConversationStore(database)
    created = first_store.create_conversation("tenant-a", "owner-1", "RAG notes")
    first_store.append_message(
        "tenant-a", "owner-1", created.conversation_id, "user", "Explain BM25"
    )
    first_store.append_message(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "assistant",
        "BM25 is a lexical ranking function.",
    )
    first_store.close()

    second_store = SQLiteConversationStore(database)
    detail = second_store.get_conversation(
        "tenant-a", "owner-1", created.conversation_id
    )

    assert detail.conversation.title == "RAG notes"
    assert detail.conversation.message_count == 2
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    assert [message.sequence for message in detail.messages] == [1, 2]
    second_store.close()


@pytest.mark.parametrize(
    ("tenant_id", "owner_id"),
    [("tenant-b", "owner-1"), ("tenant-a", "owner-2")],
)
def test_cross_tenant_and_cross_owner_reads_and_appends_are_indistinguishable(
    tmp_path, tenant_id, owner_id
):
    store = SQLiteConversationStore(tmp_path / "isolated.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")

    with pytest.raises(ConversationNotFoundError, match="not found"):
        store.get_conversation(tenant_id, owner_id, created.conversation_id)
    with pytest.raises(ConversationNotFoundError, match="not found"):
        store.append_message(
            tenant_id, owner_id, created.conversation_id, "user", "unauthorized"
        )

    assert store.list_conversations(tenant_id, owner_id) == []
    assert store.delete_conversation(tenant_id, owner_id, created.conversation_id) is False
    assert store.get_conversation(
        "tenant-a", "owner-1", created.conversation_id
    ).conversation.message_count == 0
    store.close()


def test_idempotent_turn_reservation_prevents_duplicate_work_and_commits_atomically(
    tmp_path,
):
    store = SQLiteConversationStore(tmp_path / "idempotency-reservation.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")
    request_hash = "e" * 64
    reservation = store.reserve_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "request-reserved-001",
        request_hash,
    )

    assert reservation.claim_token
    assert reservation.cached_turn is None
    with pytest.raises(IdempotencyInProgressError, match="already in progress"):
        store.reserve_idempotent_turn(
            "tenant-a",
            "owner-1",
            created.conversation_id,
            "request-reserved-001",
            request_hash,
        )

    completed = store.append_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "question",
        "verified answer",
        expected_message_count=0,
        idempotency_key="request-reserved-001",
        request_hash=request_hash,
        response_metadata={"result": "verified"},
        claim_token=reservation.claim_token,
    )
    replay_reservation = store.reserve_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "request-reserved-001",
        request_hash,
    )
    detail = store.get_conversation("tenant-a", "owner-1", created.conversation_id)

    assert completed.replayed is False
    assert replay_reservation.claim_token is None
    assert replay_reservation.cached_turn is not None
    assert replay_reservation.cached_turn.replayed is True
    assert len(detail.messages) == 2
    assert (
        store._connection.execute(
            "SELECT COUNT(*) FROM conversation_turn_reservations"
        ).fetchone()[0]
        == 0
    )
    store.close()


def test_expired_idempotency_reservation_is_fenced_from_late_commit(
    tmp_path, monkeypatch
):
    store = SQLiteConversationStore(tmp_path / "idempotency-reservation-expiry.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")
    original_now = datetime.now(UTC)
    monkeypatch.setattr(store, "_now", lambda: original_now)
    original = store.reserve_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "request-reserved-002",
        "f" * 64,
        lease_seconds=30,
    )

    monkeypatch.setattr(
        store, "_now", lambda: original_now + timedelta(seconds=31)
    )
    reclaimed = store.reserve_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "request-reserved-002",
        "f" * 64,
        lease_seconds=30,
    )

    assert original.claim_token != reclaimed.claim_token
    assert (
        store._connection.execute(
            "SELECT COUNT(*) FROM conversation_turn_reservations"
        ).fetchone()[0]
        == 1
    )
    with pytest.raises(IdempotencyReservationLostError, match="no longer owns"):
        store.append_idempotent_turn(
            "tenant-a",
            "owner-1",
            created.conversation_id,
            "stale question",
            "stale answer",
            expected_message_count=0,
            idempotency_key="request-reserved-002",
            request_hash="f" * 64,
            response_metadata={"result": "stale"},
            claim_token=original.claim_token,
        )

    detail = store.get_conversation("tenant-a", "owner-1", created.conversation_id)
    assert detail.messages == []
    store.close()


def test_releasing_failed_idempotent_turn_allows_safe_retry(tmp_path):
    store = SQLiteConversationStore(tmp_path / "idempotency-release.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")
    first = store.reserve_idempotent_turn(
        "tenant-a", "owner-1", created.conversation_id, "retry-key-001", "1" * 64
    )

    store.release_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "retry-key-001",
        first.claim_token,
    )
    retry = store.reserve_idempotent_turn(
        "tenant-a", "owner-1", created.conversation_id, "retry-key-001", "1" * 64
    )

    assert retry.claim_token
    assert retry.claim_token != first.claim_token
    assert retry.cached_turn is None
    store.close()


def test_idempotent_turn_completion_requires_an_owned_claim_token(tmp_path):
    store = SQLiteConversationStore(tmp_path / "idempotency-token-required.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")

    with pytest.raises(ValueError, match="claim_token is required"):
        store.append_idempotent_turn(
            "tenant-a",
            "owner-1",
            created.conversation_id,
            "question",
            "answer",
            expected_message_count=0,
            idempotency_key="token-required-001",
            request_hash="2" * 64,
            response_metadata={"result": "answer"},
            claim_token="",
        )

    assert store.get_conversation(
        "tenant-a", "owner-1", created.conversation_id
    ).messages == []
    store.close()


def test_history_window_keeps_newest_complete_messages_without_truncating_text(tmp_path):
    store = SQLiteConversationStore(
        tmp_path / "history.sqlite3",
        max_message_characters=8,
        max_history_messages=5,
        max_history_characters=10,
    )
    created = store.create_conversation("tenant-a", "owner-1")
    for content in ("aaaa", "bbbb", "cccccc", "dddddd"):
        store.append_message(
            "tenant-a", "owner-1", created.conversation_id, "user", content
        )

    detail = store.get_conversation("tenant-a", "owner-1", created.conversation_id)

    assert [message.content for message in detail.messages] == ["dddddd"]
    assert detail.messages[0].sequence == 4
    assert detail.history_truncated is True
    store.close()


def test_history_message_count_limit_and_owner_conversation_quota(tmp_path):
    store = SQLiteConversationStore(
        tmp_path / "limits.sqlite3",
        max_conversations_per_owner=1,
        max_messages_per_conversation=1,
    )
    created = store.create_conversation("tenant-a", "owner-1")
    with pytest.raises(ConversationLimitError, match="conversations"):
        store.create_conversation("tenant-a", "owner-1")

    store.append_message(
        "tenant-a", "owner-1", created.conversation_id, "user", "first"
    )
    with pytest.raises(ConversationLimitError, match="messages"):
        store.append_message(
            "tenant-a", "owner-1", created.conversation_id, "user", "second"
        )
    store.close()


def test_message_content_and_role_are_validated(tmp_path):
    store = SQLiteConversationStore(
        tmp_path / "validation.sqlite3", max_message_characters=8
    )
    created = store.create_conversation("tenant-a", "owner-1")

    with pytest.raises(ValueError, match="content"):
        store.append_message(
            "tenant-a", "owner-1", created.conversation_id, "user", "   "
        )
    with pytest.raises(ValueError, match="content"):
        store.append_message(
            "tenant-a", "owner-1", created.conversation_id, "user", "123456789"
        )
    with pytest.raises(ValueError, match="role"):
        store.append_message(
            "tenant-a", "owner-1", created.conversation_id, "system", "bad"
        )
    store.close()


def test_expired_conversations_are_purged_with_cascaded_messages(tmp_path):
    store = SQLiteConversationStore(tmp_path / "retention.sqlite3", retention_days=1)
    created = store.create_conversation("tenant-a", "owner-1")
    store.append_message(
        "tenant-a", "owner-1", created.conversation_id, "user", "old content"
    )
    store._connection.execute(
        "UPDATE conversations SET expires_at = '2000-01-01T00:00:00+00:00' "
        "WHERE conversation_id = ?",
        (created.conversation_id,),
    )

    assert store.cleanup_expired() == 1
    assert store.list_conversations("tenant-a", "owner-1") == []
    remaining = store._connection.execute(
        "SELECT COUNT(*) FROM conversation_messages WHERE conversation_id = ?",
        (created.conversation_id,),
    ).fetchone()[0]
    assert remaining == 0
    store.close()


def test_expired_read_returns_not_found_and_commits_expiry_cleanup(tmp_path):
    store = SQLiteConversationStore(tmp_path / "expiry-read.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")
    store._connection.execute(
        "UPDATE conversations SET expires_at = '2000-01-01T00:00:00+00:00' "
        "WHERE conversation_id = ?",
        (created.conversation_id,),
    )

    with pytest.raises(ConversationNotFoundError):
        store.get_conversation("tenant-a", "owner-1", created.conversation_id)

    remaining = store._connection.execute(
        "SELECT COUNT(*) FROM conversations WHERE conversation_id = ?",
        (created.conversation_id,),
    ).fetchone()[0]
    assert remaining == 0
    store.close()


def test_appending_a_message_slides_the_inactivity_expiry(tmp_path):
    store = SQLiteConversationStore(tmp_path / "sliding-expiry.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")
    original_expiry = created.expires_at

    store.append_message(
        "tenant-a", "owner-1", created.conversation_id, "user", "new activity"
    )
    updated = store.get_conversation("tenant-a", "owner-1", created.conversation_id)

    assert updated.conversation.expires_at >= original_expiry
    assert updated.conversation.updated_at > created.updated_at
    store.close()


def test_database_file_is_created_with_restricted_permissions_where_supported(tmp_path):
    database = tmp_path / "private" / "conversations.sqlite3"
    store = SQLiteConversationStore(database)
    try:
        assert database.exists()
        assert database.stat().st_mode & 0o777 == 0o600
    finally:
        store.close()


def test_closed_store_rejects_future_operations(tmp_path):
    store = SQLiteConversationStore(tmp_path / "closed.sqlite3")
    store.close()

    with pytest.raises(RuntimeError, match="closed"):
        store.list_conversations("tenant-a", "owner-1")


def test_message_limit_cannot_exceed_sqlite_schema_limit(tmp_path):
    with pytest.raises(ValueError, match="8000"):
        SQLiteConversationStore(
            tmp_path / "too-large.sqlite3",
            max_message_characters=8_001,
        )


def test_append_turn_persists_user_and_assistant_atomically(tmp_path):
    store = SQLiteConversationStore(tmp_path / "turn.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")

    user_message, assistant_message = store.append_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "What is RRF?",
        "RRF combines ranked lists.",
        expected_message_count=0,
    )

    detail = store.get_conversation("tenant-a", "owner-1", created.conversation_id)
    assert user_message.sequence == 1
    assert user_message.role == "user"
    assert assistant_message.sequence == 2
    assert assistant_message.role == "assistant"
    assert [message.content for message in detail.messages] == [
        "What is RRF?",
        "RRF combines ranked lists.",
    ]
    store.close()


def test_append_turn_rejects_stale_history_without_partial_writes(tmp_path):
    store = SQLiteConversationStore(tmp_path / "turn-conflict.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")
    store.append_message(
        "tenant-a", "owner-1", created.conversation_id, "user", "concurrent input"
    )

    with pytest.raises(ConversationConflictError, match="changed"):
        store.append_turn(
            "tenant-a",
            "owner-1",
            created.conversation_id,
            "stale question",
            "stale answer",
            expected_message_count=0,
        )

    detail = store.get_conversation("tenant-a", "owner-1", created.conversation_id)
    assert [message.content for message in detail.messages] == ["concurrent input"]
    store.close()


def test_append_turn_message_quota_failure_writes_neither_message(tmp_path):
    store = SQLiteConversationStore(
        tmp_path / "turn-quota.sqlite3",
        max_messages_per_conversation=1,
    )
    created = store.create_conversation("tenant-a", "owner-1")

    with pytest.raises(ConversationLimitError):
        store.append_turn(
            "tenant-a",
            "owner-1",
            created.conversation_id,
            "user question",
            "assistant answer",
            expected_message_count=0,
        )

    assert store.get_conversation(
        "tenant-a", "owner-1", created.conversation_id
    ).messages == []
    store.close()


def test_idempotent_turn_replays_original_messages_and_response_after_restart(tmp_path):
    database = tmp_path / "idempotent-turn.sqlite3"
    store = SQLiteConversationStore(database)
    created = store.create_conversation("tenant-a", "owner-1")
    metadata = {
        "answer": {"status": "abstained", "claims": [], "abstention_reason": "No evidence."},
        "answer_markdown": "No evidence.",
        "history_truncated": False,
    }
    reservation = store.reserve_idempotent_turn(
        "tenant-a", "owner-1", created.conversation_id, "request-001", "a" * 64
    )

    first = store.append_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "What is RRF?",
        "No evidence.",
        expected_message_count=0,
        idempotency_key="request-001",
        request_hash="a" * 64,
        response_metadata=metadata,
        claim_token=reservation.claim_token,
    )
    replay = store.get_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "request-001",
        "a" * 64,
    )
    store.close()

    restarted = SQLiteConversationStore(database)
    replay_after_restart = restarted.get_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "request-001",
        "a" * 64,
    )
    detail = restarted.get_conversation(
        "tenant-a", "owner-1", created.conversation_id
    )

    assert first.replayed is False
    assert replay is not None and replay.replayed is True
    assert replay_after_restart is not None and replay_after_restart.replayed is True
    assert replay_after_restart.user_message == first.user_message
    assert replay_after_restart.assistant_message == first.assistant_message
    assert replay_after_restart.response_metadata == metadata
    assert len(detail.messages) == 2
    restarted.close()


def test_idempotent_turn_key_cannot_be_reused_for_a_different_request(tmp_path):
    store = SQLiteConversationStore(tmp_path / "idempotency-conflict.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")
    reservation = store.reserve_idempotent_turn(
        "tenant-a", "owner-1", created.conversation_id, "request-002", "b" * 64
    )
    store.append_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "first question",
        "first answer",
        expected_message_count=0,
        idempotency_key="request-002",
        request_hash="b" * 64,
        response_metadata={"result": "first"},
        claim_token=reservation.claim_token,
    )

    with pytest.raises(IdempotencyConflictError, match="different request"):
        store.get_idempotent_turn(
            "tenant-a",
            "owner-1",
            created.conversation_id,
            "request-002",
            "c" * 64,
        )

    detail = store.get_conversation("tenant-a", "owner-1", created.conversation_id)
    assert [message.content for message in detail.messages] == [
        "first question",
        "first answer",
    ]
    store.close()


def test_idempotent_turn_replay_is_scoped_to_the_conversation_owner(tmp_path):
    store = SQLiteConversationStore(tmp_path / "idempotency-scope.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")
    reservation = store.reserve_idempotent_turn(
        "tenant-a", "owner-1", created.conversation_id, "request-003", "d" * 64
    )
    store.append_idempotent_turn(
        "tenant-a",
        "owner-1",
        created.conversation_id,
        "private question",
        "private answer",
        expected_message_count=0,
        idempotency_key="request-003",
        request_hash="d" * 64,
        response_metadata={"result": "private"},
        claim_token=reservation.claim_token,
    )

    assert (
        store.get_idempotent_turn(
            "tenant-b",
            "owner-1",
            created.conversation_id,
            "request-003",
            "d" * 64,
        )
        is None
    )
    assert (
        store.get_idempotent_turn(
            "tenant-a",
            "owner-2",
            created.conversation_id,
            "request-003",
            "d" * 64,
        )
        is None
    )
    store.close()


def test_database_schema_rejects_system_messages_directly(tmp_path):
    store = SQLiteConversationStore(tmp_path / "schema.sqlite3")
    created = store.create_conversation("tenant-a", "owner-1")

    with pytest.raises(sqlite3.IntegrityError):
        store._connection.execute(
            """INSERT INTO conversation_messages
            (message_id, conversation_id, sequence, role, content, created_at)
            VALUES ('bad', ?, 1, 'system', 'bad role', '2026-01-01T00:00:00+00:00')""",
            (created.conversation_id,),
        )
    store.close()