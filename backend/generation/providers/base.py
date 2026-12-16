"""Provider-neutral chat-completion contracts."""

from collections.abc import Iterator
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """A text-only chat message for the initial generation workflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    """Validated settings and optional JSON Schema for one completion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1, max_length=20)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0, allow_inf_nan=False)
    max_completion_tokens: int = Field(default=1_200, ge=1, le=32_768)
    response_schema: dict[str, Any] | None = None
    response_schema_name: str = Field(
        default="knowledgepilot_answer",
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )
    strict_json_schema: bool = True


class ChatCompletionResponse(BaseModel):
    """Normalized text result from a chat-completion provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = Field(min_length=1)
    model: str = Field(min_length=1)
    finish_reason: str = Field(min_length=1)
    provider: str = Field(min_length=1)


class ChatCompletionChunk(BaseModel):
    """One provider stream delta or its terminal completion metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = ""
    model: str | None = None
    finish_reason: str | None = None
    provider: str | None = None


@runtime_checkable
class ChatCompletionProvider(Protocol):
    """Structural interface implemented by real and fake LLM providers."""

    def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Return one completion or raise a provider-specific exception."""

    def stream(self, request: ChatCompletionRequest) -> Iterator[ChatCompletionChunk]:
        """Yield text deltas followed by one chunk with finish metadata."""
