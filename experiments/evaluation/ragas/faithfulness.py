"""Faithfulness inputs and scoring for completed KnowledgePilot answers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

FAITHFULNESS_INPUT_SCHEMA_VERSION = "ragas-faithfulness-input-v1"

class EvidencePassageLike(Protocol):
    """Structural view of a bounded generation passage without importing runtime packages."""

    evidence_id: str
    rank: int
    filename: str
    page_number: int | None
    text: str


class FaithfulnessContext(BaseModel):
    """Exact retrieved passage text plus source provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(min_length=1)
    rank: int = Field(ge=1)
    source: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    text: str = Field(min_length=1)


class FaithfulnessSample(BaseModel):
    """One answered RAG turn with the exact passages supplied to generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["ragas-faithfulness-input-v1"] = (
        FAITHFULNESS_INPUT_SCHEMA_VERSION
    )
    sample_id: str = Field(min_length=1)
    user_input: str = Field(min_length=1, max_length=2_000)
    response: str = Field(min_length=1, max_length=20_000)
    retrieved_contexts: list[FaithfulnessContext] = Field(min_length=1, max_length=8)
    dataset_version: str = Field(min_length=1)
    fold_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)


class FaithfulnessMetric(Protocol):
    """Minimal Ragas metric protocol required by this module."""

    async def ascore(
        self,
        user_input: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> object:
        """Return a Ragas metric result containing a numeric ``value``."""


class FaithfulnessScore(BaseModel):
    """Per-sample score; failures are never silently converted to zero."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    status: Literal["scored", "error", "invalid_score"]
    score: float | None = None
    error_type: str | None = None


def build_faithfulness_sample(
    *,
    sample_id: str,
    answer_status: str,
    user_input: str,
    answer_claims: Sequence[str],
    retrieved_passages: Sequence[EvidencePassageLike],
    dataset_version: str,
    fold_id: str,
    provider: str,
    model: str,
    embedding_model: str,
) -> FaithfulnessSample | None:
    """Build an evaluation input only for a completed, non-empty answer.

    Abstentions, retrieval failures, and other non-answer outcomes are outside
    the faithfulness metric's domain and return ``None``. The passage text is
    copied from the exact bounded ``EvidenceContext`` used for generation.
    """

    if answer_status != "answered":
        return None
    response = "\n\n".join(claim.strip() for claim in answer_claims if claim.strip())
    if not response:
        raise ValueError("An answered response must contain non-empty claims")
    if not retrieved_passages:
        raise ValueError("Faithfulness requires the retrieved passages used for generation")

    contexts = [
        FaithfulnessContext(
            evidence_id=passage.evidence_id,
            rank=passage.rank,
            source=passage.filename,
            page_number=passage.page_number,
            text=passage.text,
        )
        for passage in retrieved_passages
    ]
    return FaithfulnessSample(
        sample_id=sample_id,
        user_input=user_input,
        response=response,
        retrieved_contexts=contexts,
        dataset_version=dataset_version,
        fold_id=fold_id,
        provider=provider,
        model=model,
        embedding_model=embedding_model,
    )


async def score_faithfulness_sample(
    sample: FaithfulnessSample,
    metric: FaithfulnessMetric,
) -> FaithfulnessScore:
    """Score one answered sample while preserving provider failures as errors."""

    try:
        result = await metric.ascore(
            user_input=sample.user_input,
            response=sample.response,
            retrieved_contexts=[item.text for item in sample.retrieved_contexts],
        )
    except Exception as exc:  # noqa: BLE001 - preserve per-sample evaluation status
        return FaithfulnessScore(
            sample_id=sample.sample_id,
            status="error",
            error_type=type(exc).__name__,
        )

    raw_value = getattr(result, "value", None)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return FaithfulnessScore(
            sample_id=sample.sample_id,
            status="invalid_score",
            error_type="NonNumericMetricValue",
        )
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return FaithfulnessScore(
            sample_id=sample.sample_id,
            status="invalid_score",
            error_type="OutOfRangeMetricValue",
        )
    return FaithfulnessScore(sample_id=sample.sample_id, status="scored", score=value)


async def score_faithfulness_samples(
    samples: Sequence[FaithfulnessSample],
    metric: FaithfulnessMetric,
) -> list[FaithfulnessScore]:
    """Score samples sequentially to bound provider load and preserve order."""

    results = []
    for sample in samples:
        results.append(await score_faithfulness_sample(sample, metric))
    return results