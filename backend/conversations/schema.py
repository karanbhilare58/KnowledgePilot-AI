"""Validated public and internal contracts for conversation memory."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ConversationRole = Literal["user", "assistant"]


class ConversationMessage(BaseModel):
    """One persisted user or assistant message in chronological order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    role: ConversationRole
    content: str = Field(min_length=1)
    created_at: str = Field(min_length=1)


class ConversationSummary(BaseModel):
    """Conversation metadata safe to return without exposing stored messages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: str = Field(min_length=1)
    title: str = Field(min_length=1, max_length=120)
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)
    expires_at: str = Field(min_length=1)
    message_count: int = Field(ge=0)


class ConversationDetail(BaseModel):
    """Conversation plus the bounded, newest-first-selected history window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation: ConversationSummary
    messages: list[ConversationMessage] = Field(default_factory=list)
    history_truncated: bool = False