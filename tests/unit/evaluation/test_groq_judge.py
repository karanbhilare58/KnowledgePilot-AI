"""Evaluation-environment tests for the Ragas Groq judge adapter."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

pytest.importorskip("ragas")
pytest.importorskip("openai")

from experiments.evaluation.ragas.groq_judge import (
    GROQ_OPENAI_COMPATIBLE_BASE_URL,
    create_groq_ragas_judge,
)


class JudgeReply(BaseModel):
    verdict: str
    reason: str


def test_groq_judge_uses_openai_compatible_api_and_parses_result() -> None:
    captured: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["payload"] = json.loads(await request.aread())
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ragas-test",
                "object": "chat.completion",
                "created": 1,
                "model": "openai/gpt-oss-120b",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "verdict": "supported",
                                    "reason": "Mocked structured result",
                                }
                            ),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 8,
                    "total_tokens": 20,
                },
            },
        )

    async def exercise() -> JudgeReply:
        transport = httpx.MockTransport(handler)
        http_client = httpx.AsyncClient(transport=transport)
        judge = create_groq_ragas_judge(
            api_key="test-only-not-a-real-key",
            model="openai/gpt-oss-120b",
            http_client=http_client,
        )
        try:
            return await judge.llm.agenerate(
                "Assess whether the claim is supported.", JudgeReply
            )
        finally:
            await judge.aclose()

    result = asyncio.run(exercise())
    payload = captured["payload"]
    assert result.verdict == "supported"
    assert result.reason == "Mocked structured result"
    assert captured["url"] == (
        f"{GROQ_OPENAI_COMPATIBLE_BASE_URL}/chat/completions"
    )
    assert captured["authorization"] == "Bearer test-only-not-a-real-key"
    assert isinstance(payload, dict)
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["response_format"] == {"type": "json_object"}


def test_model_resolution_prefers_ragas_specific_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_VERIFIER_MODEL", "verifier-model")
    monkeypatch.setenv("GROQ_MODEL", "answer-model")
    monkeypatch.setenv("RAGAS_GROQ_MODEL", "evaluation-model")

    async def exercise() -> None:
        judge = create_groq_ragas_judge(api_key="test-key")
        try:
            assert judge.model == "evaluation-model"
        finally:
            await judge.aclose()

    asyncio.run(exercise())


def test_missing_groq_key_fails_before_client_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        create_groq_ragas_judge()


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timeout_is_rejected(timeout: float) -> None:
    with pytest.raises((TypeError, ValueError), match="timeout_seconds"):
        create_groq_ragas_judge(api_key="test-key", timeout_seconds=timeout)


@pytest.mark.parametrize("retries", [-1, 6, True, 1.5])
def test_invalid_retry_budget_is_rejected(retries: int) -> None:
    with pytest.raises((TypeError, ValueError), match="max_retries"):
        create_groq_ragas_judge(api_key="test-key", max_retries=retries)