import pytest
from pydantic import ValidationError

from backend.generation.providers.base import ChatCompletionRequest, ChatMessage


def test_chat_request_rejects_non_finite_temperature():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="Return JSON.")],
            temperature=float("nan"),
        )


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_chat_request_rejects_temperature_outside_provider_range(temperature):
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="Return JSON.")],
            temperature=temperature,
        )


def test_chat_request_rejects_empty_message_list():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=[])
