"""Runner tests for Answer Relevancy and reviewed-reference Answer Correctness."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("ragas")

from experiments.evaluation.golden.dataset import (
    build_golden_template,
)
from experiments.evaluation.golden.dataset import (
    load_source_dataset as load_golden_source_dataset,
)
from experiments.evaluation.ragas import run_answer_metrics
from experiments.evaluation.ragas.answer_metrics import (
    ANSWER_METRICS_INPUT_SCHEMA_VERSION,
    AnswerMetricsSample,
)
from experiments.evaluation.ragas.context_metrics import (
    build_reference_answer_template,
    load_source_dataset,
    sha256_file,
)


def create_answer_files(tmp_path: Path, *, approved: bool):
    dataset_path = tmp_path / "dataset.json"
    dataset = {
        "version": "4.0.0",
        "documents": ["docs/manual.md"],
        "queries": [
            {
                "id": "Q-test-1",
                "query": "What does the sample setting do?",
                "answerable": True,
                "split": "test",
                "relevant_evidence": [
                    {
                        "source": "docs/manual.md",
                        "evidence": "The sample setting enables bounded retries.",
                        "grade": 3,
                    }
                ],
            }
        ],
    }
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    dataset_hash = sha256_file(dataset_path)

    answer_path = tmp_path / "answers.jsonl"
    metadata = {
        "dataset_sha256": dataset_hash,
        "dataset_version": "4.0.0",
        "fold_id": "fold_a",
        "query_ids": ["Q-test-1"],
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "answer_model": "qwen/qwen3.8-27b",
        "verifier_model": "qwen/qwen3.8-27b",
    }
    sample = AnswerMetricsSample(
        sample_id="Q-test-1",
        user_input="What does the sample setting do?",
        response="The sample setting enables bounded retries.",
        dataset_version="4.0.0",
        dataset_sha256=dataset_hash,
        fold_id="fold_a",
        provider="groq",
        model="qwen/qwen3.8-27b",
        verifier_model="qwen/qwen3.8-27b",
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    answer_path.write_text(
        json.dumps(
            {
                "record_type": "metadata",
                "schema_version": ANSWER_METRICS_INPUT_SCHEMA_VERSION,
                "metadata": metadata,
            }
        )
        + "\n"
        + json.dumps({"record_type": "sample", **sample.model_dump(mode="json")})
        + "\n",
        encoding="utf-8",
    )

    dataset_payload = load_source_dataset(dataset_path)
    reference_header, reference_rows = build_reference_answer_template(
        dataset_payload,
        dataset_path=dataset_path,
        split="test",
    )
    if approved:
        reference_rows[0].update(
            {
                "reference_answer": "The sample setting enables bounded retries.",
                "review_status": "approved",
                "reviewed_by": "reviewer-01",
                "human_review_attested": True,
            }
        )
    reference_path = tmp_path / "references.jsonl"
    reference_path.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in [reference_header, *reference_rows]
        ),
        encoding="utf-8",
    )
    return dataset_path, answer_path, reference_path


def create_approved_golden_file(dataset_path: Path, golden_path: Path) -> None:
    source = load_golden_source_dataset(dataset_path)
    metadata, cases = build_golden_template(
        dataset=source,
        dataset_path=dataset_path,
        split="test",
    )
    approved_cases = [
        case.model_copy(
            update={
                "reference_answer": "The sample setting enables bounded retries.",
                "review_status": "approved",
                "reviewed_by": "independent-reviewer-01",
                "human_review_attested": True,
            }
        )
        for case in cases
    ]
    metadata = {
        **metadata,
        "review_status": "approved",
        "answerable_count": len(approved_cases),
        "unanswerable_count": 0,
    }
    records = [
        {
            "record_type": "metadata",
            "schema_version": "knowledgepilot-golden-case-v1",
            "metadata": metadata,
        },
        *[
            {"record_type": "case", **case.model_dump(mode="json")}
            for case in approved_cases
        ],
    ]
    golden_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


class FakeJudge:
    llm = object()
    model = "mock-groq-judge"

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return None


class FakeEmbeddings:
    def __init__(self, *, project_root):
        self.model = "BAAI/bge-small-en-v1.5"
        self.dimension = 384
        self.closed = False

    def close(self):
        self.closed = True


class FakeRelevancy:
    def __init__(self, *, llm, embeddings, strictness):
        self.embeddings = embeddings
        self.strictness = strictness

    async def ascore(self, **kwargs):
        assert kwargs["user_input"] == "What does the sample setting do?"
        return SimpleNamespace(value=0.9)


class FakeCorrectness:
    def __init__(self, *, llm, embeddings, weights, beta):
        self.embeddings = embeddings
        self.weights = weights
        self.beta = beta

    async def ascore(self, **kwargs):
        assert kwargs["reference"] == "The sample setting enables bounded retries."
        return SimpleNamespace(value=0.86)


def patch_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        run_answer_metrics,
        "create_groq_ragas_judge",
        lambda **kwargs: FakeJudge(),
    )
    monkeypatch.setattr(run_answer_metrics, "ProjectBgeEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(run_answer_metrics, "AnswerRelevancy", FakeRelevancy)
    monkeypatch.setattr(run_answer_metrics, "AnswerCorrectness", FakeCorrectness)


def test_runner_scores_relevancy_and_blocks_correctness_without_references(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_runner(monkeypatch)
    dataset_path, answer_path, _ = create_answer_files(tmp_path, approved=False)
    output_path = tmp_path / "scores.json"

    report = asyncio.run(
        run_answer_metrics.evaluate_answer_metrics(
            input_path=answer_path,
            dataset_path=dataset_path,
            output_path=output_path,
        )
    )

    assert report["answer_relevancy"]["mean"] == 0.9
    assert report["answer_relevancy"]["scored_count"] == 1
    assert report["answer_correctness"]["status"] == "blocked_missing_approved_references"
    assert report["answer_correctness"]["mean"] is None
    assert json.loads(output_path.read_text())["answer_correctness"]["status"] == (
        "blocked_missing_approved_references"
    )


def test_runner_scores_answer_correctness_only_with_approved_references(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_runner(monkeypatch)
    dataset_path, answer_path, reference_path = create_answer_files(
        tmp_path,
        approved=True,
    )
    report = asyncio.run(
        run_answer_metrics.evaluate_answer_metrics(
            input_path=answer_path,
            dataset_path=dataset_path,
            reference_answers_path=reference_path,
            output_path=tmp_path / "scores.json",
        )
    )

    assert report["answer_correctness"]["status"] == "scored"
    assert report["answer_correctness"]["mean"] == 0.86
    assert report["answer_correctness"]["answered_reference_match_count"] == 1


def test_runner_accepts_canonical_golden_dataset_for_answer_correctness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_runner(monkeypatch)
    dataset_path, answer_path, _ = create_answer_files(tmp_path, approved=False)
    golden_path = tmp_path / "golden.approved.jsonl"
    create_approved_golden_file(dataset_path, golden_path)

    report = asyncio.run(
        run_answer_metrics.evaluate_answer_metrics(
            input_path=answer_path,
            dataset_path=dataset_path,
            golden_dataset_path=golden_path,
            output_path=tmp_path / "golden-answer-scores.json",
        )
    )

    assert report["answer_correctness"]["status"] == "scored"
    assert report["answer_correctness"]["mean"] == 0.86
    assert report["answer_correctness"]["reference_source"] == (
        "knowledgepilot-golden-dataset"
    )
    assert report["answer_correctness"]["reference_count"] == 1


def test_runner_rejects_pending_reference_before_embedding_or_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, answer_path, reference_path = create_answer_files(
        tmp_path,
        approved=False,
    )

    def unexpected(*args, **kwargs):
        pytest.fail("Embedding/judge must not start when references are pending")

    monkeypatch.setattr(run_answer_metrics, "ProjectBgeEmbeddings", unexpected)
    monkeypatch.setattr(run_answer_metrics, "create_groq_ragas_judge", unexpected)

    with pytest.raises(ValueError, match="human-reviewed before scoring"):
        asyncio.run(
            run_answer_metrics.evaluate_answer_metrics(
                input_path=answer_path,
                dataset_path=dataset_path,
                reference_answers_path=reference_path,
                output_path=tmp_path / "scores.json",
            )
        )