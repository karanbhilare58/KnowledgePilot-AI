import httpx
import pytest

from backend.generation.providers.base import ChatCompletionRequest, ChatMessage
from backend.generation.providers.groq import (
    GroqAuthenticationError,
    GroqAvailabilityError,
    GroqChatCompletionProvider,
    GroqRateLimitError,
    GroqRequestError,
    GroqResponseError,
)

SUCCESS_BODY = {
    "id": "chatcmpl-test",
    "model": "test-model",
    "choices": [
        {
            "index": 0,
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
}


def make_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages=[
            ChatMessage(role="system", content="Return JSON."),
            ChatMessage(role="user", content="Answer the question."),
        ],
        temperature=0.1,
        max_completion_tokens=512,
    )


def make_provider(handler, *, max_retries=0, sleep=lambda _: None):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GroqChatCompletionProvider(
        model="test-model",
        api_key="test-secret",
        client=client,
        max_retries=max_retries,
        retry_backoff_seconds=0.2,
        sleep=sleep,
    )
    return provider, client


def test_provider_sends_groq_chat_completion_request_and_normalizes_response():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers["Authorization"]
        captured["body"] = __import__("json").loads(request.content)
        return httpx.Response(200, json=SUCCESS_BODY)

    provider, client = make_provider(handler)
    try:
        result = provider.complete(make_request())
    finally:
        client.close()

    assert captured["url"] == (
        "https://api.groq.com/openai/v1/chat/completions"
    )
    assert captured["authorization"] == "Bearer test-secret"
    assert captured["body"]["model"] == "test-model"
    assert captured["body"]["max_completion_tokens"] == 512
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert captured["body"]["stream"] is False
    assert captured["body"]["n"] == 1
    assert result.content == SUCCESS_BODY["choices"][0]["message"]["content"]
    assert result.finish_reason == "stop"
    assert result.provider == "groq"


def test_provider_keeps_strict_json_schema_for_non_streaming_requests():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = __import__("json").loads(request.content)
        return httpx.Response(200, json=SUCCESS_BODY)

    provider, client = make_provider(handler)
    try:
        request = make_request().model_copy(
            update={
                "response_schema": {
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": ["status"],
                    "additionalProperties": False,
                },
                "response_schema_name": "test_answer",
                "strict_json_schema": True,
            }
        )
        provider.complete(request)
    finally:
        client.close()

    response_format = captured["body"]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "test_answer"
    assert response_format["json_schema"]["strict"] is True


def test_provider_streams_sse_deltas_and_uses_json_object_mode_for_schema_request():
    captured = {}
    first_delta = {
        "model": "test-model",
        "choices": [
            {"index": 0, "delta": {"content": '{"status":"abstained",'}, "finish_reason": None}
        ],
    }
    second_delta = {
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "delta": {"content": '"claims":[],"abstention_reason":"No evidence."}'},
                "finish_reason": None,
            }
        ],
    }
    final_delta = {
        "model": "test-model",
        "choices": [
            {"index": 0, "delta": {}, "finish_reason": "stop"}
        ],
    }

    def event(payload):
        return f"data: {__import__('json').dumps(payload)}\n\n"

    body = "".join(
        [event(first_delta), event(second_delta), event(final_delta), "data: [DONE]\n\n"]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = __import__("json").loads(request.content)
        captured["accept"] = request.headers["Accept"]
        return httpx.Response(
            200,
            text=body,
            headers={"Content-Type": "text/event-stream"},
        )

    provider, client = make_provider(handler)
    try:
        request = make_request().model_copy(
            update={
                "response_schema": {
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": ["status"],
                    "additionalProperties": False,
                },
                "response_schema_name": "test_answer",
                "strict_json_schema": True,
            }
        )
        chunks = list(provider.stream(request))
    finally:
        client.close()

    assert captured["body"]["stream"] is True
    assert captured["body"]["n"] == 1
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert captured["accept"] == "text/event-stream"
    assert "".join(chunk.content for chunk in chunks) == (
        '{"status":"abstained","claims":[],"abstention_reason":"No evidence."}'
    )
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].provider == "groq"


def test_provider_rejects_stream_without_done_marker():
    event = (
        'data: {"model":"test-model","choices":[{"index":0,'
        '"delta":{"content":"partial"},"finish_reason":"stop"}]}\n\n'
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=event)

    provider, client = make_provider(handler)
    try:
        with pytest.raises(GroqResponseError, match="terminal marker"):
            list(provider.stream(make_request()))
    finally:
        client.close()


def test_provider_rejects_non_text_stream_delta():
    event = (
        'data: {"model":"test-model","choices":[{"index":0,'
        '"delta":{"content":0},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=event)

    provider, client = make_provider(handler)
    try:
        with pytest.raises(GroqResponseError, match="non-text content"):
            list(provider.stream(make_request()))
    finally:
        client.close()


def test_provider_retries_temporary_server_errors_then_succeeds():
    attempts = []
    delays = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return httpx.Response(200, json=SUCCESS_BODY)

    provider, client = make_provider(
        handler,
        max_retries=2,
        sleep=delays.append,
    )
    try:
        result = provider.complete(make_request())
    finally:
        client.close()

    assert result.model == "test-model"
    assert len(attempts) == 2
    assert delays == [0.2]


def test_provider_retries_network_errors_with_bounded_backoff():
    attempts = []
    delays = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200, json=SUCCESS_BODY)

    provider, client = make_provider(
        handler,
        max_retries=1,
        sleep=delays.append,
    )
    try:
        result = provider.complete(make_request())
    finally:
        client.close()

    assert result.provider == "groq"
    assert len(attempts) == 2
    assert delays == [0.2]


def test_provider_does_not_retry_authentication_failure():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    provider, client = make_provider(handler, max_retries=3)
    try:
        with pytest.raises(GroqAuthenticationError, match="authentication failed"):
            provider.complete(make_request())
    finally:
        client.close()

    assert len(attempts) == 1


def test_provider_includes_structured_output_failure_details():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Failed to generate JSON. Please adjust your prompt.",
                    "code": "json_validate_failed",
                    "failed_generation": '{"checks": [broken output]}',
                }
            },
        )

    provider, client = make_provider(handler)
    try:
        with pytest.raises(GroqRequestError) as error:
            provider.complete(make_request())
    finally:
        client.close()

    assert "code=json_validate_failed" in str(error.value)
    assert "failed_generation=" in str(error.value)
    assert "broken output" in str(error.value)


def test_provider_retries_rate_limit_and_raises_typed_error_when_exhausted():
    attempts = []
    delays = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(
            429,
            headers={"Retry-After": "0.5"},
            json={"error": {"message": "rate limit"}},
        )

    provider, client = make_provider(
        handler,
        max_retries=2,
        sleep=delays.append,
    )
    try:
        with pytest.raises(GroqRateLimitError, match="rate limit"):
            provider.complete(make_request())
    finally:
        client.close()

    assert len(attempts) == 3
    assert delays == [0.5, 0.5]


def test_provider_does_not_retry_daily_token_limit():
    attempts = []
    delays = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(
            429,
            headers={"Retry-After": "60"},
            json={
                "error": {
                    "message": "Rate limit reached for organization `org_secret123` on tokens per day (TPD): limit exhausted. Please try again in 19m30.288s.",
                    "code": "rate_limit_exceeded",
                }
            },
        )

    provider, client = make_provider(
        handler,
        max_retries=2,
        sleep=delays.append,
    )
    try:
        with pytest.raises(GroqRateLimitError, match="tokens per day") as error:
            provider.complete(make_request())
    finally:
        client.close()

    assert len(attempts) == 1
    assert delays == []
    assert "org_secret123" not in str(error.value)
    assert "organization `[redacted]`" in str(error.value)
    with pytest.raises(GroqRateLimitError, match="request skipped"):
        provider.complete(make_request())
    assert len(attempts) == 1


def test_provider_uses_token_reset_header_when_retry_after_is_absent():
    attempts = []
    delays = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(
                429,
                headers={"x-ratelimit-reset-tokens": "690ms"},
                json={"error": {"message": "token rate limit"}},
            )
        return httpx.Response(200, json=SUCCESS_BODY)

    provider, client = make_provider(
        handler,
        max_retries=1,
        sleep=delays.append,
    )
    try:
        result = provider.complete(make_request())
    finally:
        client.close()

    assert result.provider == "groq"
    assert len(attempts) == 2
    assert delays == [pytest.approx(0.69)]


def test_provider_does_not_retry_bad_request():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(400, json={"error": {"message": "bad model"}})

    provider, client = make_provider(handler, max_retries=2)
    try:
        with pytest.raises(GroqRequestError, match="bad model"):
            provider.complete(make_request())
    finally:
        client.close()

    assert len(attempts) == 1


def test_provider_raises_availability_error_after_retries():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(503, json={"error": {"message": "unavailable"}})

    provider, client = make_provider(handler, max_retries=1)
    try:
        with pytest.raises(GroqAvailabilityError, match="unavailable"):
            provider.complete(make_request())
    finally:
        client.close()

    assert len(attempts) == 2


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"choices": []},
        {"choices": [{"message": {"content": "hi"}}]},
        {"choices": [{"finish_reason": "stop", "message": {"content": None}}]},
    ],
)
def test_provider_rejects_malformed_response_envelopes(payload):
    provider, client = make_provider(
        lambda _: httpx.Response(200, json=payload)
    )
    try:
        with pytest.raises(GroqResponseError):
            provider.complete(make_request())
    finally:
        client.close()


def test_provider_uses_production_default_model_and_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    provider = GroqChatCompletionProvider(api_key="test-secret")
    try:
        assert provider.model == "openai/gpt-oss-120b"
    finally:
        provider.close()

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqChatCompletionProvider(model="test-model")


def test_provider_validates_retry_and_timeout_configuration():
    with pytest.raises(ValueError, match="max_retries"):
        GroqChatCompletionProvider(
            model="test-model",
            api_key="test-secret",
            max_retries=-1,
        )

    with pytest.raises(ValueError, match="timeout_seconds"):
        GroqChatCompletionProvider(
            model="test-model",
            api_key="test-secret",
            timeout_seconds=0,
        )
