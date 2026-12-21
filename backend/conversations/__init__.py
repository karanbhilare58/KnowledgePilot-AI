"""Tenant- and owner-scoped conversation memory contracts and storage."""

from backend.conversations.context import build_conversation_retrieval_query
from backend.conversations.schema import (
    ConversationDetail,
    ConversationMessage,
    ConversationRole,
    ConversationSummary,
)
from backend.conversations.sqlite_store import (
    ConversationConflictError,
    ConversationLimitError,
    ConversationNotFoundError,
    IdempotencyConflictError,
    IdempotencyInProgressError,
    IdempotencyReservationLostError,
    IdempotentConversationTurn,
    IdempotentTurnReservation,
    SQLiteConversationStore,
)

__all__ = [
    "ConversationConflictError",
    "ConversationDetail",
    "ConversationLimitError",
    "ConversationMessage",
    "ConversationNotFoundError",
    "ConversationRole",
    "ConversationSummary",
    "IdempotencyConflictError",
    "IdempotencyInProgressError",
    "IdempotencyReservationLostError",
    "IdempotentConversationTurn",
    "IdempotentTurnReservation",
    "SQLiteConversationStore",
    "build_conversation_retrieval_query",
]