import json

import httpx

from backend.generation.prompts import GENERATED_ANSWER_JSON_SCHEMA
from backend.generation.providers.base import ChatCompletionRequest, ChatMessage
from backend.generation.providers.groq import GroqChatCompletionProvider


def test_provider_uses_strict_json_schema_when_schema_is_supplied():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                '{"status":"abstained","claims":[],'
                                '"abstention_reason":"No evidence."}'
                            ),
                        },
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GroqChatCompletionProvider(
        model="openai/gpt-oss-120b",
        api_key="test-secret",
        client=client,
    )
    request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Return the answer JSON.")],
        response_schema=GENERATED_ANSWER_JSON_SCHEMA,
        response_schema_name="knowledgepilot_answer",
        strict_json_schema=True,
    )

    try:
        result = provider.complete(request)
    finally:
        client.close()

    response_format = captured["body"]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "knowledgepilot_answer"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"] == GENERATED_ANSWER_JSON_SCHEMA
    assert result.provider == "groq"
