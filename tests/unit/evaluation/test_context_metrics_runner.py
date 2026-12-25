"""Offline runner tests for Ragas Context Precision and Context Recall."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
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
from experiments.evaluation.ragas import run_context_metrics
from experiments.evaluation.ragas.context_metrics import (
    CONTEXT_INPUT_SCHEMA_VERSION,
    build_reference_answer_template,
    load_source_dataset,
    sha256_file,
)


def create_source_files(tmp_path: Path, *, approved: bool) -> tuple[Path, Path, Path]:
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
    payload = load_source_dataset(dataset_path)
    header, rows = build_reference_answer_template(
        payload,
        dataset_path=dataset_path,
        split="test",
    )
    row = rows[0]
    if approved:
        row.update(
            {
                "reference_answer": "The sample setting enables bounded retries.",
                "review_status": "approved",
                "reviewed_by": "technical-reviewer-01",
                "human_review_attested": True,
            }
        )
    reference_path = tmp_path / "references.jsonl"
    reference_path.write_text(
        "".join(json.dumps(item) + "\n" for item in [header, row]),
        encoding="utf-8",
    )

    context_path = tmp_path / "contexts.jsonl"
    context_header = {
        "record_type": "metadata",
        "schema_version": CONTEXT_INPUT_SCHEMA_VERSION,
        "metadata": {
            "dataset_sha256": sha256_file(dataset_path),
            "dataset_version": "4.0.0",
            "split": "test",
            "fold_ids": ["fold_a"],
            "expected_test_query_ids": ["Q-test-1"],
        },
    }
    context_record = {
        "record_type": "sample",
        "schema_version": CONTEXT_INPUT_SCHEMA_VERSION,
        "query_id": "Q-test-1",
        "fold_id": "fold_a",
        "user_input": "What does the sample setting do?",
        "retrieved_contexts": [
            {
                "evidence_id": "chunk-1",
                "rank": 1,
                "source": "docs/manual.md",
                "page_number": None,
                "text": "The sample setting enables bounded retries.",
            }
        ],
    }
    context_path.write_text(
        json.dumps(context_header) + "\n" + json.dumps(context_record) + "\n",
        encoding="utf-8",
    )
    return dataset_path, reference_path, context_path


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


def create_ai_reviewed_golden_file(dataset_path: Path, golden_path: Path) -> None:
    source = load_golden_source_dataset(dataset_path)
    metadata, cases = build_golden_template(
        dataset=source,
        dataset_path=dataset_path,
        split="test",
    )
    reviewed_at = datetime.now(UTC)
    model = "test/qwen-reviewer"
    prompt_version = "test-golden-review-v1"
    prompt_hash = "a" * 64
    reviewed_cases = [
        case.model_copy(
            update={
                "reference_answer": "The sample setting enables bounded retries.",
                "review_status": "ai_reviewed",
                "reviewed_by": None,
                "human_review_attested": False,
                "review_method": "ai",
                "review_model": model,
                "review_prompt_version": prompt_version,
                "review_prompt_sha256": prompt_hash,
                "review_timestamp": reviewed_at,
                "review_confidence": 0.96,
                "review_rationale": "The exact pinned source passage directly answers the question.",
            }
        )
        for case in cases
    ]
    metadata = {
        **metadata,
        "review_status": "ai_reviewed",
        "review_method": "ai",
        "review_provider": "groq",
        "review_model": model,
        "review_prompt_version": prompt_version,
        "review_prompt_sha256": prompt_hash,
        "source_template_sha256": "b" * 64,
        "review_timestamp": reviewed_at.isoformat(),
        "review_blinding": "not_blinded_prior_context_exposure",
        "review_execution_note": "Synthetic provenance fixture for tests.",
        "minimum_confidence": 0.80,
        "ai_review_warning": "AI-generated references; not independent human gold truth.",
        "answerable_count": len(reviewed_cases),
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
            for case in reviewed_cases
        ],
    ]
    golden_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_context_metric_runner_blocks_pending_references_before_judge_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, reference_path, context_path = create_source_files(
        tmp_path,
        approved=False,
    )

    def unexpected_judge(*args, **kwargs):
        pytest.fail("Judge must not be created when references are pending")

    monkeypatch.setattr(run_context_metrics, "create_groq_ragas_judge", unexpected_judge)

    with pytest.raises(ValueError, match="human-reviewed before scoring"):
        asyncio.run(
            run_context_metrics.evaluate_context_metrics(
                dataset_path=dataset_path,
                references_path=reference_path,
                contexts_paths=[context_path],
                output_path=tmp_path / "scores.json",
            )
        )


def test_context_metric_runner_reports_precision_and_recall_with_mock_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, reference_path, context_path = create_source_files(
        tmp_path,
        approved=True,
    )

    class FakeJudge:
        llm = object()
        model = "mock-judge-model"

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return None

    class FakeMetric:
        def __init__(self, *, llm):
            self.llm = llm

        async def ascore(self, **kwargs):
            assert kwargs["user_input"] == "What does the sample setting do?"
            assert kwargs["reference"] == "The sample setting enables bounded retries."
            assert kwargs["retrieved_contexts"] == [
                "The sample setting enables bounded retries."
            ]
            value = 0.9 if isinstance(self, FakePrecision) else 0.8
            return SimpleNamespace(value=value)

    class FakePrecision(FakeMetric):
        pass

    class FakeRecall(FakeMetric):
        pass

    monkeypatch.setattr(
        run_context_metrics,
        "create_groq_ragas_judge",
        lambda **kwargs: FakeJudge(),
    )
    monkeypatch.setattr(run_context_metrics, "ContextPrecision", FakePrecision)
    monkeypatch.setattr(run_context_metrics, "ContextRecall", FakeRecall)

    output_path = tmp_path / "scores.json"
    report = asyncio.run(
        run_context_metrics.evaluate_context_metrics(
            dataset_path=dataset_path,
            references_path=reference_path,
            contexts_paths=[context_path],
            output_path=output_path,
        )
    )

    assert output_path.is_file()
    assert report["judge_model"] == "mock-judge-model"
    assert report["matched_query_count"] == 1
    assert report["context_precision"]["mean"] == 0.9
    assert report["context_recall"]["mean"] == 0.8
    assert json.loads(output_path.read_text())["split"] == "test"


def test_context_metrics_accepts_canonical_reviewed_golden_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, _, context_path = create_source_files(tmp_path, approved=False)
    golden_path = tmp_path / "golden.approved.jsonl"
    create_approved_golden_file(dataset_path, golden_path)

    class FakeJudge:
        llm = object()
        model = "mock-golden-judge"

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return None

    class FakeMetric:
        def __init__(self, *, llm):
            self.llm = llm

        async def ascore(self, **kwargs):
            assert kwargs["reference"] == "The sample setting enables bounded retries."
            return SimpleNamespace(value=0.9)

    class FakePrecision(FakeMetric):
        pass

    class FakeRecall(FakeMetric):
        pass

    monkeypatch.setattr(
        run_context_metrics,
        "create_groq_ragas_judge",
        lambda **kwargs: FakeJudge(),
    )
    monkeypatch.setattr(run_context_metrics, "ContextPrecision", FakePrecision)
    monkeypatch.setattr(run_context_metrics, "ContextRecall", FakeRecall)

    report = asyncio.run(
        run_context_metrics.evaluate_context_metrics(
            dataset_path=dataset_path,
            references_path=None,
            golden_dataset_path=golden_path,
            contexts_paths=[context_path],
            output_path=tmp_path / "golden-context-scores.json",
        )
    )

    assert report["reference_source"] == "knowledgepilot-golden-dataset"
    assert report["approved_reference_count"] == 1
    assert report["context_precision"]["mean"] == 0.9
    assert report["context_recall"]["mean"] == 0.9


def test_context_metrics_preserves_ai_review_provenance_without_human_attestation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, _, context_path = create_source_files(tmp_path, approved=False)
    golden_path = tmp_path / "golden.ai_reviewed.jsonl"
    create_ai_reviewed_golden_file(dataset_path, golden_path)

    class FakeJudge:
        llm = object()
        model = "mock-ragas-judge"

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return None

    class FakeMetric:
        def __init__(self, *, llm):
            self.llm = llm

        async def ascore(self, **kwargs):
            return SimpleNamespace(value=0.85)

    monkeypatch.setattr(
        run_context_metrics,
        "create_groq_ragas_judge",
        lambda **kwargs: FakeJudge(),
    )
    monkeypatch.setattr(run_context_metrics, "ContextPrecision", FakeMetric)
    monkeypatch.setattr(run_context_metrics, "ContextRecall", FakeMetric)

    report = asyncio.run(
        run_context_metrics.evaluate_context_metrics(
            dataset_path=dataset_path,
            references_path=None,
            golden_dataset_path=golden_path,
            contexts_paths=[context_path],
            output_path=tmp_path / "ai-reviewed-context-scores.json",
        )
    )

    assert report["reference_review_status"] == "ai_reviewed"
    assert report["reference_review_method"] == "ai"
    assert report["reference_review_model"] == "test/qwen-reviewer"
    assert report["ai_review_warning"] == "AI-generated references; not independent human gold truth."
    assert report["reviewed_reference_count"] == 1
    assert report["context_precision"]["mean"] == 0.85