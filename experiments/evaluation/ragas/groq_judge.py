"""OpenAI-compatible Groq judge client for offline Ragas evaluations.

This adapter lives exclusively under ``experiments``. It is not imported by the
production API or the Module 2 generation service.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

import httpx
from openai import AsyncOpenAI
from ragas.llms import llm_factory

DEFAULT_GROQ_EVALUATION_MODEL = "openai/gpt-oss-120b"
GROQ_OPENAI_COMPATIBLE_BASE_URL = "https://api.groq.com/openai/v1"


@dataclass(slots=True)
class GroqRagasJudge:
    """Own a Ragas LLM wrapper and the async client it uses for API calls."""

    llm: Any
    client: AsyncOpenAI
    model: str

    async def aclose(self) -> None:
        """Close the underlying async HTTP client."""

        await self.client.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()


def _resolve_model(model: str | None) -> str:
    """Resolve an explicit model before evaluation-specific and project defaults."""

    candidates = (
        model,
        os.getenv("RAGAS_GROQ_MODEL"),
        os.getenv("GROQ_VERIFIER_MODEL"),
        os.getenv("GROQ_MODEL"),
        DEFAULT_GROQ_EVALUATION_MODEL,
    )
    for candidate in candidates:
        if candidate is not None and candidate.strip():
            return candidate.strip()
    raise ValueError("A non-empty Groq evaluation model is required")


def create_groq_ragas_judge(
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout_seconds: float = 45.0,
    max_retries: int = 0,
    http_client: httpx.AsyncClient | None = None,
) -> GroqRagasJudge:
    """Build a Ragas LLM over Groq's OpenAI-compatible chat-completions API.

    The API key is read from ``GROQ_API_KEY`` when not passed explicitly. The
    client is deliberately configured with zero retries by default: quota
    failures should be recorded by the evaluation runner instead of triggering
    repeated judge requests.

    ``http_client`` is injectable for deterministic tests. The returned judge
    owns the client and must be closed with ``await judge.aclose()`` or used as
    an async context manager.
    """

    selected_api_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
    if not selected_api_key:
        raise ValueError(
            "Set GROQ_API_KEY or pass api_key to create the Ragas Groq judge"
        )
    if isinstance(timeout_seconds, bool) or not isinstance(
        timeout_seconds, (int, float)
    ):
        raise TypeError("timeout_seconds must be a finite positive number")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be a finite positive number")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise TypeError("max_retries must be an integer")
    if not 0 <= max_retries <= 5:
        raise ValueError("max_retries must be between 0 and 5")

    selected_model = _resolve_model(model)
    client = AsyncOpenAI(
        api_key=selected_api_key,
        base_url=GROQ_OPENAI_COMPATIBLE_BASE_URL,
        timeout=float(timeout_seconds),
        max_retries=max_retries,
        http_client=http_client,
    )
    llm = llm_factory(
        model=selected_model,
        provider="openai",
        client=client,
    )

    return GroqRagasJudge(llm=llm, client=client, model=selected_model)