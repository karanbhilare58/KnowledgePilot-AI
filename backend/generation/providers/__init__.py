"""Provider-neutral chat-completion contract models."""

from backend.generation.providers.base import (
    ChatCompletionProvider,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)

__all__ = [
    "ChatCompletionProvider",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
]
