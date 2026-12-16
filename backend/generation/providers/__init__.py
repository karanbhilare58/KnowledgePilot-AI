"""Provider-neutral chat-completion contract models."""

from backend.generation.providers.base import (
    ChatCompletionChunk,
    ChatCompletionProvider,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)

__all__ = [
    "ChatCompletionChunk",
    "ChatCompletionProvider",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
]
