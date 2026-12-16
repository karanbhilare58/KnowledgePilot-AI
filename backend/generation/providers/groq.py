"""Groq Chat Completions adapter using the documented HTTP API."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Iterator
from typing import Any, Self

import httpx

from backend.generation.providers.base import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
_RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
_MAX_STREAM_CHARACTERS = 100_000


class GroqProviderError(RuntimeError):
    """Base exception for Groq API failures."""


class GroqAuthenticationError(GroqProviderError):
    """The API rejected the supplied credentials."""


class GroqRateLimitError(GroqProviderError):
    """The API rate limit was reached after the configured retries."""


class GroqRequestError(GroqProviderError):
    """The API rejected the request for a non-retryable reason."""


class GroqAvailabilityError(GroqProviderError):
    """The API or network remained unavailable after retries."""


class GroqResponseError(GroqProviderError):
    """The API returned a malformed or incomplete response envelope."""


class GroqChatCompletionProvider:
    """Synchronous Groq adapter with explicit timeouts and bounded retries.

    When a response schema is supplied, the adapter uses Groq Strict JSON
    Schema mode. Requests without a schema use JSON Object Mode. Application
    parsing and validation remain enabled in both cases.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        selected_model = (
            model or os.getenv("GROQ_MODEL") or ""
        ).strip() or DEFAULT_GROQ_MODEL
        selected_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
        if not selected_key:
            raise ValueError(
                "Set api_key or provide the GROQ_API_KEY environment variable"
            )
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a finite positive number")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise TypeError("max_retries must be an integer")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if (
            not math.isfinite(retry_backoff_seconds)
            or retry_backoff_seconds < 0
        ):
            raise ValueError("retry_backoff_seconds must be finite and non-negative")

        self.model = selected_model
        self._api_key = selected_key
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep
        self._daily_quota_reset_at = 0.0
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Send one JSON or strict JSON Schema chat completion request to Groq."""

        if time.monotonic() < self._daily_quota_reset_at:
            raise GroqRateLimitError(
                "Groq daily token quota is exhausted; request skipped until "
                "the provider's reported reset time"
            )

        payload = {
            "model": self.model,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": request.temperature,
            "max_completion_tokens": request.max_completion_tokens,
            "stream": False,
            "n": 1,
        }
        if request.response_schema is None:
            payload["response_format"] = {"type": "json_object"}
        else:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.response_schema_name,
                    "strict": request.strict_json_schema,
                    "schema": request.response_schema,
                },
            }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post(
                    GROQ_CHAT_COMPLETIONS_URL,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout_seconds,
                )
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise GroqAvailabilityError(
                        "Groq request failed after network retries"
                    ) from exc
                self._sleep(self._backoff_delay(attempt))
                continue

            if response.status_code == 429 and self._is_daily_token_limit(response):
                # A daily token allowance cannot recover on the short
                # per-request retry horizon. Retrying only burns time and
                # duplicates rejected requests until the quota resets. A
                # process-local circuit breaker prevents every later
                # evaluation query from repeating the same rejected call.
                try:
                    self._raise_http_error(response)
                except GroqRateLimitError:
                    reset_delay = self._daily_token_reset_delay(response)
                    if reset_delay is not None:
                        self._daily_quota_reset_at = time.monotonic() + reset_delay
                    raise

            if (
                response.status_code in _RETRYABLE_STATUS_CODES
                and attempt < self._max_retries
            ):
                self._sleep(self._backoff_delay(attempt, response))
                continue

            if not response.is_success:
                self._raise_http_error(response)

            return self._parse_response(response)

        raise GroqAvailabilityError("Groq request exhausted its retry budget")

    def stream(
        self,
        request: ChatCompletionRequest,
    ) -> Iterator[ChatCompletionChunk]:
        """Yield Groq SSE deltas without retrying a partially consumed stream.

        The caller is responsible for buffering and validating the complete
        structured answer before exposing any generated content to a client.
        Retrying after response headers have arrived can duplicate provider
        token usage, so streaming deliberately has no automatic retry loop.
        """

        if time.monotonic() < self._daily_quota_reset_at:
            raise GroqRateLimitError(
                "Groq daily token quota is exhausted; request skipped until "
                "the provider's reported reset time"
            )

        payload = {
            "model": self.model,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": request.temperature,
            "max_completion_tokens": request.max_completion_tokens,
            "stream": True,
            "n": 1,
        }
        # Groq currently does not support Structured Outputs (json_schema)
        # together with streaming. Keep the application schema in the request
        # contract and enforce it locally after the complete stream is buffered.
        payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        model = self.model
        finish_reason: str | None = None
        saw_done = False
        received_characters = 0

        try:
            with self._client.stream(
                "POST",
                GROQ_CHAT_COMPLETIONS_URL,
                headers=headers,
                json=payload,
                timeout=self._timeout_seconds,
            ) as response:
                if not response.is_success:
                    response.read()
                    if (
                        response.status_code == 429
                        and self._is_daily_token_limit(response)
                    ):
                        reset_delay = self._daily_token_reset_delay(response)
                        if reset_delay is not None:
                            self._daily_quota_reset_at = (
                                time.monotonic() + reset_delay
                            )
                    self._raise_http_error(response)

                for line in response.iter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue

                    data = line[5:].strip()
                    if data == "[DONE]":
                        saw_done = True
                        break
                    try:
                        payload_chunk: Any = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise GroqResponseError(
                            "Groq stream contained a malformed JSON event"
                        ) from exc

                    if not isinstance(payload_chunk, dict):
                        raise GroqResponseError(
                            "Groq stream event must be a JSON object"
                        )
                    if isinstance(payload_chunk.get("error"), dict):
                        raise GroqResponseError(
                            "Groq stream returned an error event"
                        )

                    response_model = payload_chunk.get("model")
                    if isinstance(response_model, str) and response_model:
                        model = response_model

                    choices = payload_chunk.get("choices")
                    if not isinstance(choices, list):
                        raise GroqResponseError(
                            "Groq stream event is missing its choices list"
                        )
                    if not choices:
                        # Some compatible APIs may send a usage-only event.
                        continue
                    if len(choices) != 1 or not isinstance(choices[0], dict):
                        raise GroqResponseError(
                            "Groq stream must contain exactly one choice"
                        )

                    choice = choices[0]
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        raise GroqResponseError(
                            "Groq stream choice is missing its delta object"
                        )
                    content = delta.get("content", "")
                    if content is None:
                        content = ""
                    if not isinstance(content, str):
                        raise GroqResponseError(
                            "Groq stream returned non-text content"
                        )
                    received_characters += len(content)
                    if received_characters > _MAX_STREAM_CHARACTERS:
                        raise GroqResponseError(
                            "Groq stream exceeded the configured response limit"
                        )

                    chunk_finish_reason = choice.get("finish_reason")
                    if chunk_finish_reason is not None:
                        if not isinstance(chunk_finish_reason, str) or not chunk_finish_reason:
                            raise GroqResponseError(
                                "Groq stream returned an invalid finish reason"
                            )
                        finish_reason = chunk_finish_reason

                    if content:
                        yield ChatCompletionChunk(
                            content=content,
                            model=model,
                            provider="groq",
                        )

                if not saw_done:
                    raise GroqResponseError(
                        "Groq stream ended before its terminal marker"
                    )
                if not finish_reason:
                    raise GroqResponseError(
                        "Groq stream is missing its finish reason"
                    )
                if received_characters == 0:
                    raise GroqResponseError("Groq stream returned empty content")

                yield ChatCompletionChunk(
                    model=model,
                    finish_reason=finish_reason,
                    provider="groq",
                )
        except httpx.TransportError as exc:
            raise GroqAvailabilityError(
                "Groq streaming request was interrupted"
            ) from exc

    def close(self) -> None:
        """Close the HTTP client only when this adapter created it."""

        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _backoff_delay(
        self,
        attempt: int,
        response: httpx.Response | None = None,
    ) -> float:
        if response is not None:
            # Groq's Retry-After header is authoritative when present. The
            # token-reset header is always available and may use values such
            # as "690ms" or "7.66s", so consult it when Retry-After is absent.
            for header_name in ("Retry-After", "x-ratelimit-reset-tokens"):
                raw_delay = response.headers.get(header_name)
                if not raw_delay:
                    continue
                try:
                    delay = float(raw_delay)
                except ValueError:
                    value = raw_delay.strip().lower()
                    if value.endswith("ms"):
                        multiplier = 0.001
                        numeric = value[:-2]
                    elif value.endswith("s"):
                        multiplier = 1.0
                        numeric = value[:-1]
                    elif value.endswith("m"):
                        multiplier = 60.0
                        numeric = value[:-1]
                    else:
                        continue
                    try:
                        delay = float(numeric) * multiplier
                    except ValueError:
                        continue
                if math.isfinite(delay) and delay > 0:
                    return min(delay, 60.0)
        return min(self._retry_backoff_seconds * (2**attempt), 5.0)

    @staticmethod
    def _is_daily_token_limit(response: httpx.Response) -> bool:
        """Detect Groq's daily token quota, which cannot clear via short retries."""

        try:
            payload = response.json()
        except ValueError:
            return False
        if not isinstance(payload, dict):
            return False
        error = payload.get("error")
        if not isinstance(error, dict):
            return False
        message = error.get("message")
        code = error.get("code")
        text = " ".join(
            value for value in (message, code) if isinstance(value, str)
        ).casefold()
        return "tokens per day" in text or "(tpd)" in text

    @staticmethod
    def _daily_token_reset_delay(response: httpx.Response) -> float | None:
        """Extract Groq's explicit daily-quota reset wait from its error text."""

        try:
            payload = response.json()
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        error = payload.get("error")
        message = error.get("message") if isinstance(error, dict) else None
        if not isinstance(message, str):
            return None
        match = re.search(
            r"try again in\s+(?:(\d+(?:\.\d+)?)m)?"
            r"(?:(\d+(?:\.\d+)?)s)?",
            message,
            flags=re.IGNORECASE,
        )
        if match is None:
            return None
        minutes = float(match.group(1) or 0.0)
        seconds = float(match.group(2) or 0.0)
        delay = minutes * 60.0 + seconds
        return min(delay, 86_400.0) if delay > 0 else None

    @staticmethod
    def _raise_http_error(response: httpx.Response) -> None:
        detail = f"HTTP {response.status_code}"
        try:
            body = response.json()
        except ValueError:
            body = None

        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                if isinstance(error.get("message"), str):
                    detail = error["message"][:500]
                code = error.get("code")
                if isinstance(code, str) and code:
                    detail += f" [code={code[:100]}]"
                failed_generation = error.get("failed_generation")
                if not isinstance(failed_generation, str):
                    failed_generation = body.get("failed_generation")
                if isinstance(failed_generation, str) and failed_generation:
                    excerpt = " ".join(failed_generation.split())[:300]
                    detail += f" [failed_generation={excerpt!r}]"

        detail = re.sub(
            r"(organization\s+`)[^`]+(`)",
            r"\1[redacted]\2",
            detail,
            flags=re.IGNORECASE,
        )

        status = response.status_code
        if status in {401, 403}:
            raise GroqAuthenticationError(f"Groq authentication failed: {detail}")
        if status == 429:
            raise GroqRateLimitError(f"Groq rate limit exceeded: {detail}")
        if status >= 500 or status in _RETRYABLE_STATUS_CODES:
            raise GroqAvailabilityError(f"Groq service unavailable: {detail}")
        raise GroqRequestError(f"Groq rejected the request: {detail}")

    def _parse_response(self, response: httpx.Response) -> ChatCompletionResponse:
        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise GroqResponseError("Groq returned a non-JSON response body") from exc

        if not isinstance(payload, dict):
            raise GroqResponseError("Groq response must be a JSON object")

        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise GroqResponseError("Groq response must contain exactly one choice")

        choice = choices[0]
        if not isinstance(choice, dict):
            raise GroqResponseError("Groq response choice must be an object")

        message = choice.get("message")
        if not isinstance(message, dict):
            raise GroqResponseError("Groq response is missing its message object")

        content = message.get("content")
        finish_reason = choice.get("finish_reason")
        response_model = payload.get("model") or self.model
        if not isinstance(content, str) or not content.strip():
            raise GroqResponseError("Groq response has empty or non-text content")
        if not isinstance(finish_reason, str) or not finish_reason:
            raise GroqResponseError("Groq response is missing finish_reason")
        if not isinstance(response_model, str) or not response_model:
            raise GroqResponseError("Groq response is missing the model identifier")

        return ChatCompletionResponse(
            content=content,
            model=response_model,
            finish_reason=finish_reason,
            provider="groq",
        )
