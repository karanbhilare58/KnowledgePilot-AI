"""Answer Relevancy and Answer Correctness input contracts and scorers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

ANSWER_METRICS_INPUT_SCHEMA_VERSION = "ragas-answer-metrics-input-v1"


class AnswerMetricsSample(BaseModel):
    """One completed generated answer paired with its original question."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["ragas-answer-metrics-input-v1"] = (
        ANSWER_METRICS_INPUT_SCHEMA_VERSION
    )
    sample_id: str = Field(min_length=1)
    user_input: str = Field(min_length=1, max_length=2_000)
    response: str = Field(min_length=1, max_length=20_000)
    dataset_version: str = Field(min_length=1)
    dataset_sha256: str = Field(min_length=64, max_length=64)
    fold_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    verifier_model: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)


class AnswerMetricsMetric(Protocol):
    """Ragas metric protocol shared by AnswerRelevancy/AnswerCorrectness."""

    async def ascore(self, **kwargs: Any) -> object:
        """Return a result containing a numeric value."""


class AnswerMetricScore(BaseModel):
    """A validated per-sample score or explicit non-scored status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    status: Literal["scored", "error", "invalid_score"]
    score: float | None = None
    error_type: str | None = None


def build_answer_metrics_sample(
    *,
    sample_id: str,
    answer_status: str,
    user_input: str,
    answer_claims: Sequence[str],
    dataset_version: str,
    dataset_sha256: str,
    fold_id: str,
    provider: str,
    model: str,
    verifier_model: str,
    embedding_model: str,
) -> AnswerMetricsSample | None:
    """Create a scoring row only for completed answers, not abstentions/errors."""

    if answer_status != "answered":
        return None
    response = "\n\n".join(
        claim.strip() for claim in answer_claims if isinstance(claim, str) and claim.strip()
    )
    if not response:
        raise ValueError("An answered response must contain non-empty claims")
    return AnswerMetricsSample(
        sample_id=sample_id,
        user_input=user_input,
        response=response,
        dataset_version=dataset_version,
        dataset_sha256=dataset_sha256,
        fold_id=fold_id,
        provider=provider,
        model=model,
        verifier_model=verifier_model,
        embedding_model=embedding_model,
    )


async def _score_one(
    *,
    sample: AnswerMetricsSample,
    metric: AnswerMetricsMetric,
    reference: str | None = None,
) -> AnswerMetricScore:
    arguments: dict[str, Any] = {
        "user_input": sample.user_input,
        "response": sample.response,
    }
    if reference is not None:
        arguments["reference"] = reference
    try:
        result = await metric.ascore(**arguments)
    except Exception as exc:  # noqa: BLE001 - provider failures remain visible per sample
        return AnswerMetricScore(
            sample_id=sample.sample_id,
            status="error",
            error_type=type(exc).__name__,
        )
    try:
        score = float(getattr(result, "value", None))
    except (TypeError, ValueError):
        return AnswerMetricScore(
            sample_id=sample.sample_id,
            status="invalid_score",
            error_type="NonNumericMetricValue",
        )
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        return AnswerMetricScore(
            sample_id=sample.sample_id,
            status="invalid_score",
            error_type="OutOfRangeMetricValue",
        )
    return AnswerMetricScore(sample_id=sample.sample_id, status="scored", score=score)


async def score_answer_relevancy(
    samples: Sequence[AnswerMetricsSample],
    metric: AnswerMetricsMetric,
) -> list[AnswerMetricScore]:
    """Score relevance sequentially to bound judge and embedding load."""

    results = []
    for sample in samples:
        results.append(await _score_one(sample=sample, metric=metric))
    return results


async def score_answer_correctness(
    samples: Sequence[AnswerMetricsSample],
    references: dict[str, str],
    metric: AnswerMetricsMetric,
) -> list[AnswerMetricScore]:
    """Score only answer/reference intersections; absent references are not zero."""

    results = []
    for sample in samples:
        reference = references.get(sample.sample_id)
        if reference is None:
            continue
        results.append(
            await _score_one(sample=sample, metric=metric, reference=reference)
        )
    return results