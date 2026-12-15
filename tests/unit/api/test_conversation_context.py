import pytest

from backend.conversations import build_conversation_retrieval_query
from backend.conversations.schema import ConversationMessage


def make_message(sequence: int, role: str, content: str) -> ConversationMessage:
    return ConversationMessage(
        message_id=f"m{sequence}",
        conversation_id="c1",
        sequence=sequence,
        role=role,
        content=content,
        created_at="2026-12-15T00:00:00+00:00",
    )


def test_retrieval_query_includes_recent_history_and_preserves_current_question():
    history = [
        make_message(1, "user", "How does Redis TTL work?"),
        make_message(2, "assistant", "The guide describes expiry after 60 seconds."),
    ]

    query = build_conversation_retrieval_query(
        "What about eviction?", history
    )

    assert "How does Redis TTL work?" in query
    assert "The guide describes expiry after 60 seconds." in query
    assert query.endswith("Current question: What about eviction?")


def test_retrieval_query_is_bounded_and_does_not_truncate_current_question():
    history = [make_message(1, "user", "old context " * 100)]
    current_question = "specific follow-up question"

    query = build_conversation_retrieval_query(
        current_question,
        history,
        max_query_characters=100,
    )

    assert len(query) <= 100
    assert current_question in query


def test_retrieval_query_omits_history_when_question_uses_full_budget():
    question = "q" * 2_000
    query = build_conversation_retrieval_query(
        question,
        [make_message(1, "user", "previous topic")],
    )

    assert query == question


def test_retrieval_query_validates_limits():
    with pytest.raises(ValueError, match="cannot be empty"):
        build_conversation_retrieval_query("   ", [])
    with pytest.raises(ValueError, match="fit the current question"):
        build_conversation_retrieval_query("too long", [], max_query_characters=2)
    with pytest.raises(ValueError, match="cannot be negative"):
        build_conversation_retrieval_query("question", [], max_history_messages=-1)