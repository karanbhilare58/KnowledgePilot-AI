"""Deterministic contracts for Ragas answer metrics."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from experiments.evaluation.ragas.answer_metrics import (
    build_answer_metrics_sample,
    score_answer_correctness,
    score_answer_relevancy,
)


def make_sample():
    sample = build_answer_metrics_sample(
        sample_id="Q072",
        answer_status="answered",
        user_input="What does the service store?",
        answer_claims=["The service stores configuration.", "It stores no credentials."],
        dataset_version="4.0.0",
        dataset_sha256="a" * 64,
        fold_id="fold_a",
        provider="groq",
        model="qwen/qwen3.8-27b",
        verifier_model="qwen/qwen3.8-27b",
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    assert sample is not None
    return sample


class FakeMetric:
    def __init__(self, *, value=0.8, error=None):
        self.value = value
        self.error = error
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(value=self.value)


def test_builder_joins_verified_claims_and_preserves_dataset_provenance():
    sample = make_sample()

    assert sample.sample_id == "Q072"
    assert sample.response == (
        "The service stores configuration.\n\nIt stores no credentials."
    )
    assert sample.dataset_sha256 == "a" * 64
    assert sample.embedding_model == "BAAI/bge-small-en-v1.5"


def test_builder_excludes_abstentions_and_rejects_empty_answered_claims():
    common = {
        "sample_id": "Q073",
        "user_input": "Question?",
        "dataset_version": "4.0.0",
        "dataset_sha256": "b" * 64,
        "fold_id": "fold_a",
        "provider": "groq",
        "model": "test-model",
        "verifier_model": "test-model",
        "embedding_model": "BAAI/bge-small-en-v1.5",
    }
    assert (
        build_answer_metrics_sample(
            **common,
            answer_status="abstained",
            answer_claims=[],
        )
        is None
    )
    with pytest.raises(ValueError, match="non-empty claims"):
        build_answer_metrics_sample(
            **common,
            answer_status="answered",
            answer_claims=[],
        )


def test_answer_relevancy_scores_question_and_response():
    metric = FakeMetric(value=0.91)
    rows = asyncio.run(score_answer_relevancy([make_sample()], metric))

    assert rows[0].status == "scored"
    assert rows[0].score == 0.91
    assert metric.calls == [
        {
            "user_input": "What does the service store?",
            "response": "The service stores configuration.\n\nIt stores no credentials.",
        }
    ]


def test_answer_correctness_uses_only_matching_approved_reference_values():
    metric = FakeMetric(value=0.88)
    rows = asyncio.run(
        score_answer_correctness(
            [make_sample()],
            {"Q072": "The service stores configuration."},
            metric,
        )
    )

    assert rows[0].status == "scored"
    assert rows[0].score == 0.88
    assert metric.calls[0]["reference"] == "The service stores configuration."


def test_answer_correctness_does_not_score_without_matching_reference():
    metric = FakeMetric(value=0.88)
    rows = asyncio.run(score_answer_correctness([make_sample()], {}, metric))

    assert rows == []
    assert metric.calls == []


def test_metric_errors_are_not_converted_to_zero_scores():
    rows = asyncio.run(
        score_answer_relevancy(
            [make_sample()],
            FakeMetric(error=TimeoutError("synthetic judge timeout")),
        )
    )

    assert rows[0].status == "error"
    assert rows[0].score is None
    assert rows[0].error_type == "TimeoutError"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1, "invalid"])
def test_invalid_answer_metric_scores_are_rejected(value):
    rows = asyncio.run(score_answer_relevancy([make_sample()], FakeMetric(value=value)))

    assert rows[0].status == "invalid_score"
    assert rows[0].score is None