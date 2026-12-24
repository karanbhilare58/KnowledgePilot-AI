"""Deterministic contract tests for Ragas faithfulness inputs and scoring."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from experiments.evaluation.ragas.faithfulness import (
    FaithfulnessSample,
    build_faithfulness_sample,
    score_faithfulness_sample,
)


def make_passage() -> SimpleNamespace:
    return SimpleNamespace(
        evidence_id="chunk-001",
        rank=1,
        filename="docs/configuration.md",
        page_number=2,
        text="A ConfigMap stores non-confidential configuration data.",
    )


def make_sample() -> FaithfulnessSample:
    sample = build_faithfulness_sample(
        sample_id="Q-001",
        answer_status="answered",
        user_input="What does a ConfigMap store?",
        answer_claims=["A ConfigMap stores non-confidential configuration data."],
        retrieved_passages=[make_passage()],
        dataset_version="4.0.0",
        fold_id="fold_a",
        provider="groq",
        model="qwen/qwen3.8-27b",
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    assert sample is not None
    return sample


class FakeMetric:
    def __init__(self, *, value: object = 0.75, error: Exception | None = None) -> None:
        self.value = value
        self.error = error
        self.received: dict[str, object] | None = None

    async def ascore(self, **kwargs: object) -> object:
        self.received = kwargs
        if self.error is not None:
            raise self.error
        return SimpleNamespace(value=self.value)


def test_builder_preserves_exact_context_and_joins_claims() -> None:
    sample = make_sample()

    assert sample.sample_id == "Q-001"
    assert sample.user_input == "What does a ConfigMap store?"
    assert sample.response == "A ConfigMap stores non-confidential configuration data."
    assert sample.retrieved_contexts[0].evidence_id == "chunk-001"
    assert sample.retrieved_contexts[0].text == make_passage().text
    assert sample.retrieved_contexts[0].page_number == 2


def test_builder_excludes_abstentions() -> None:
    sample = build_faithfulness_sample(
        sample_id="Q-002",
        answer_status="abstained",
        user_input="Unsupported question",
        answer_claims=[],
        retrieved_passages=[],
        dataset_version="4.0.0",
        fold_id="fold_a",
        provider="groq",
        model="test-model",
        embedding_model="test-embedding",
    )

    assert sample is None


def test_builder_rejects_answered_record_without_claims_or_context() -> None:
    common = {
        "sample_id": "Q-003",
        "answer_status": "answered",
        "user_input": "Question?",
        "dataset_version": "4.0.0",
        "fold_id": "fold_a",
        "provider": "groq",
        "model": "test-model",
        "embedding_model": "test-embedding",
    }
    with pytest.raises(ValueError, match="non-empty claims"):
        build_faithfulness_sample(
            **common,
            answer_claims=[],
            retrieved_passages=[make_passage()],
        )
    with pytest.raises(ValueError, match="retrieved passages"):
        build_faithfulness_sample(
            **common,
            answer_claims=["An answer."],
            retrieved_passages=[],
        )


def test_metric_receives_user_question_response_and_exact_passages() -> None:
    sample = make_sample()
    metric = FakeMetric(value=0.875)

    result = asyncio.run(score_faithfulness_sample(sample, metric))

    assert result.status == "scored"
    assert result.score == 0.875
    assert metric.received == {
        "user_input": sample.user_input,
        "response": sample.response,
        "retrieved_contexts": [make_passage().text],
    }


def test_metric_exception_is_reported_as_error_not_zero() -> None:
    result = asyncio.run(
        score_faithfulness_sample(
            make_sample(),
            FakeMetric(error=TimeoutError("synthetic timeout")),
        )
    )

    assert result.status == "error"
    assert result.score is None
    assert result.error_type == "TimeoutError"


@pytest.mark.parametrize(
    ("value", "expected_error"),
    [
        ("not-a-number", "NonNumericMetricValue"),
        (float("nan"), "OutOfRangeMetricValue"),
        (1.01, "OutOfRangeMetricValue"),
        (-0.01, "OutOfRangeMetricValue"),
    ],
)
def test_invalid_metric_scores_are_not_accepted(
    value: object,
    expected_error: str,
) -> None:
    result = asyncio.run(score_faithfulness_sample(make_sample(), FakeMetric(value=value)))

    assert result.status == "invalid_score"
    assert result.score is None
    assert result.error_type == expected_error