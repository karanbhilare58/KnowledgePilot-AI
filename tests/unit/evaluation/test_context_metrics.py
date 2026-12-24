"""Pure contract tests for review-gated context metrics."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.evaluation.ragas.context_metrics import (
    CONTEXT_INPUT_SCHEMA_VERSION,
    REFERENCE_ANSWER_SCHEMA_VERSION,
    ContextRetrievalSample,
    ReferenceAnswerRecord,
    build_context_retrieval_sample,
    build_reference_answer_template,
    load_approved_reference_answers,
    load_context_retrieval_inputs,
    load_source_dataset,
    merge_context_retrieval_inputs,
    score_context_metric,
    validate_test_reference_context_coverage,
    write_reference_answer_template,
)


def write_dataset(path: Path) -> dict:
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
            },
            {
                "id": "Q-test-2",
                "query": "Which timeout is configured?",
                "answerable": True,
                "split": "test",
                "relevant_evidence": [
                    {
                        "source": "docs/manual.md",
                        "evidence": "The timeout defaults to five seconds.",
                        "grade": 3,
                    }
                ],
            },
            {
                "id": "Q-cal-1",
                "query": "How are retries bounded?",
                "answerable": True,
                "split": "calibration",
                "relevant_evidence": [
                    {
                        "source": "docs/manual.md",
                        "evidence": "Retries are limited to three attempts.",
                        "grade": 3,
                    }
                ],
            },
            {
                "id": "Q-test-no-answer",
                "query": "What is the undocumented mode?",
                "answerable": False,
                "split": "test",
                "relevant_evidence": [],
                "unanswerable_reason": "Not present in source.",
            },
        ],
    }
    path.write_text(json.dumps(dataset), encoding="utf-8")
    return dataset


def write_reference_file(path: Path, dataset_path: Path, *, approved: bool) -> None:
    dataset = load_source_dataset(dataset_path)
    header, rows = build_reference_answer_template(
        dataset,
        dataset_path=dataset_path,
        split="test",
    )
    for row in rows:
        row["reference_answer"] = "The sample setting enables bounded retries."
        if approved:
            row["review_status"] = "approved"
            row["reviewed_by"] = "technical-reviewer-01"
            row["human_review_attested"] = True
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in [header, *rows]),
        encoding="utf-8",
    )


def write_context_file(path: Path, dataset_path: Path, *, contexts: list[dict]) -> None:
    from experiments.evaluation.ragas.context_metrics import sha256_file

    header = {
        "record_type": "metadata",
        "schema_version": CONTEXT_INPUT_SCHEMA_VERSION,
        "metadata": {
            "dataset_sha256": sha256_file(dataset_path),
            "dataset_version": "4.0.0",
            "split": "test",
            "fold_id": "fold_a",
            "fold_ids": ["fold_a"],
            "expected_test_query_ids": ["Q-test-1"],
        },
    }
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in [header, *contexts]),
        encoding="utf-8",
    )


def test_test_template_contains_only_answerable_test_questions(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    dataset = write_dataset(dataset_path)

    header, rows = build_reference_answer_template(
        dataset,
        dataset_path=dataset_path,
        split="test",
    )

    assert header["schema_version"] == REFERENCE_ANSWER_SCHEMA_VERSION
    assert header["metadata"]["reference_answer_count"] == 2
    assert {row["query_id"] for row in rows} == {"Q-test-1", "Q-test-2"}
    assert all(row["reference_answer"] is None for row in rows)
    assert all(row["review_status"] == "pending" for row in rows)
    assert all(row["human_review_attested"] is False for row in rows)


def test_template_writer_creates_reviewable_jsonl(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    output_path = tmp_path / "references.jsonl"
    write_dataset(dataset_path)

    count = write_reference_answer_template(
        dataset_path=dataset_path,
        output_path=output_path,
        split="test",
    )

    assert count == 2
    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert records[0]["record_type"] == "metadata"
    assert records[0]["metadata"]["source_dataset_sha256"]
    assert len(records) == 3

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_reference_answer_template(
            dataset_path=dataset_path,
            output_path=output_path,
            split="test",
        )


def test_pending_references_are_rejected_for_scoring(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    reference_path = tmp_path / "references.jsonl"
    write_dataset(dataset_path)
    write_reference_file(reference_path, dataset_path, approved=False)

    with pytest.raises(ValueError, match="human-reviewed before scoring"):
        load_approved_reference_answers(
            reference_path=reference_path,
            dataset_path=dataset_path,
        )


def test_approved_reference_set_must_be_complete_for_answerable_test_ids(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "dataset.json"
    reference_path = tmp_path / "references.jsonl"
    write_dataset(dataset_path)
    write_reference_file(reference_path, dataset_path, approved=True)
    rows = [json.loads(line) for line in reference_path.read_text().splitlines()]
    reference_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows[:-1]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="incomplete for the selected split"):
        load_approved_reference_answers(
            reference_path=reference_path,
            dataset_path=dataset_path,
        )


@pytest.mark.parametrize(
    ("raw_score", "expected_status"),
    [(float("nan"), "invalid_score"), (1.2, "invalid_score"), ("bad", "invalid_score")],
)
def test_context_metric_invalid_scores_are_not_reported_as_valid(
    raw_score: object,
    expected_status: str,
) -> None:
    reference = ReferenceAnswerRecord(
        query_id="Q-test-1",
        user_input="Question?",
        reference_answer="The answer.",
        evidence_spans=[
            {"source": "docs/manual.md", "evidence": "Source span.", "grade": 3}
        ],
        review_status="approved",
        reviewed_by="reviewer",
        human_review_attested=True,
    )
    context = ContextRetrievalSample(
        query_id="Q-test-1",
        fold_id="fold_a",
        user_input="Question?",
        retrieved_contexts=[
            {
                "evidence_id": "chunk-1",
                "rank": 1,
                "source": "docs/manual.md",
                "text": "A context.",
            }
        ],
    )

    class FakeMetric:
        async def ascore(self, **kwargs: object) -> object:
            return SimpleNamespace(value=raw_score)

    result = asyncio.run(
        score_context_metric(
            references={"Q-test-1": reference},
            contexts={"Q-test-1": context},
            metric=FakeMetric(),
        )
    )
    assert result[0].status == expected_status
    assert result[0].score is None


def test_approved_references_require_human_attestation() -> None:
    with pytest.raises(ValueError, match="human_review_attested=true"):
        ReferenceAnswerRecord(
            query_id="Q-test-1",
            user_input="Question?",
            reference_answer="An answer.",
            evidence_spans=[
                {
                    "source": "docs/manual.md",
                    "evidence": "An exact span.",
                    "grade": 3,
                }
            ],
            review_status="approved",
            reviewed_by="reviewer",
            human_review_attested=False,
        )


def test_approved_references_must_match_pinned_questions_and_qrels(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    reference_path = tmp_path / "references.jsonl"
    write_dataset(dataset_path)
    write_reference_file(reference_path, dataset_path, approved=True)

    metadata, references = load_approved_reference_answers(
        reference_path=reference_path,
        dataset_path=dataset_path,
    )

    assert metadata["split"] == "test"
    assert set(references) == {"Q-test-1", "Q-test-2"}
    assert references["Q-test-1"].review_status == "approved"

    lines = [json.loads(line) for line in reference_path.read_text().splitlines()]
    lines[1]["evidence_spans"][0]["evidence"] = "Changed unsupported evidence."
    reference_path.write_text("".join(json.dumps(row) + "\n" for row in lines))
    with pytest.raises(ValueError, match="Evidence span mismatch"):
        load_approved_reference_answers(
            reference_path=reference_path,
            dataset_path=dataset_path,
        )


def test_stale_dataset_hash_invalidates_reference_answers(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    reference_path = tmp_path / "references.jsonl"
    dataset = write_dataset(dataset_path)
    write_reference_file(reference_path, dataset_path, approved=True)
    dataset["queries"][0]["query"] += " changed"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="dataset hash changed"):
        load_approved_reference_answers(
            reference_path=reference_path,
            dataset_path=dataset_path,
        )


def test_context_input_loader_preserves_retrieved_passages(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    context_path = tmp_path / "contexts.jsonl"
    write_dataset(dataset_path)
    write_context_file(
        context_path,
        dataset_path,
        contexts=[
            {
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
                        "page_number": 3,
                        "text": "The sample setting enables bounded retries.",
                    }
                ],
            }
        ],
    )

    metadata, contexts = load_context_retrieval_inputs(context_path)

    assert metadata["fold_id"] == "fold_a"
    assert contexts["Q-test-1"].retrieved_contexts[0].page_number == 3


def test_context_export_merge_rejects_reused_fold_and_validates_manifest(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "dataset.json"
    context_path = tmp_path / "contexts.jsonl"
    write_dataset(dataset_path)
    write_context_file(
        context_path,
        dataset_path,
        contexts=[
            {
                "record_type": "sample",
                "schema_version": CONTEXT_INPUT_SCHEMA_VERSION,
                "query_id": "Q-test-1",
                "fold_id": "fold_a",
                "user_input": "What does the sample setting do?",
                "retrieved_contexts": [],
            }
        ],
    )

    metadata, samples = merge_context_retrieval_inputs([context_path])
    assert metadata["fold_ids"] == ["fold_a"]
    assert set(samples) == {"Q-test-1"}

    with pytest.raises(ValueError, match="Duplicate context-retrieval fold"):
        merge_context_retrieval_inputs([context_path, context_path])


def test_test_reference_context_coverage_allows_unanswerable_without_reference() -> None:
    reference = ReferenceAnswerRecord(
        query_id="Q-test-1",
        user_input="Question?",
        reference_answer="The answer.",
        evidence_spans=[
            {"source": "docs/manual.md", "evidence": "Source span.", "grade": 3}
        ],
        review_status="approved",
        reviewed_by="reviewer",
        human_review_attested=True,
    )
    contexts = {
        query_id: ContextRetrievalSample(
            query_id=query_id,
            fold_id="fold_a",
            user_input="Question?",
            retrieved_contexts=[],
        )
        for query_id in ("Q-test-1", "Q-test-2", "Q-test-unanswerable")
    }

    validate_test_reference_context_coverage(
        references={"Q-test-1": reference, "Q-test-2": reference.model_copy(update={"query_id": "Q-test-2"})},
        contexts=contexts,
        expected_test_query_ids=("Q-test-1", "Q-test-2", "Q-test-unanswerable"),
    )

    with pytest.raises(ValueError, match="exactly cover the test query manifest"):
        validate_test_reference_context_coverage(
            references={"Q-test-1": reference},
            contexts={"Q-test-1": contexts["Q-test-1"]},
            expected_test_query_ids=("Q-test-1", "Q-test-2"),
        )


def test_retrieval_export_builder_preserves_top_k_rank_and_source() -> None:
    retrieval = SimpleNamespace(
        query="What does the sample setting do?",
        results=[
            SimpleNamespace(
                chunk_id="chunk-2",
                rank=2,
                filename="manual.md",
                page_number=4,
                text="Second retrieved passage.",
                metadata={"source_path": "docs/manual.md"},
            ),
            SimpleNamespace(
                chunk_id="chunk-1",
                rank=1,
                filename="manual.md",
                page_number=2,
                text="First retrieved passage.",
                metadata={"source_path": "docs/manual.md"},
            ),
        ],
    )

    sample = build_context_retrieval_sample(
        query_id="Q-test-1",
        fold_id="fold_a",
        retrieval=retrieval,
        max_passages=1,
    )

    assert sample.query_id == "Q-test-1"
    assert sample.user_input == retrieval.query
    assert len(sample.retrieved_contexts) == 1
    assert sample.retrieved_contexts[0].evidence_id == "chunk-1"
    assert sample.retrieved_contexts[0].source == "docs/manual.md"


def test_context_metric_scoring_preserves_errors_and_empty_retrievals() -> None:
    reference = ReferenceAnswerRecord(
        query_id="Q-test-1",
        user_input="Question?",
        reference_answer="The answer.",
        evidence_spans=[
            {"source": "docs/manual.md", "evidence": "Source span.", "grade": 3}
        ],
        review_status="approved",
        reviewed_by="reviewer",
        human_review_attested=True,
    )
    empty = ContextRetrievalSample(
        query_id="Q-test-1",
        fold_id="fold_a",
        user_input="Question?",
        retrieved_contexts=[],
    )

    class FakeMetric:
        async def ascore(self, **kwargs: object) -> object:
            return SimpleNamespace(value=0.8)

    no_context = asyncio.run(
        score_context_metric(
            references={"Q-test-1": reference},
            contexts={"Q-test-1": empty},
            metric=FakeMetric(),
        )
    )
    assert no_context[0].status == "no_retrieved_context"
    assert no_context[0].score is None

    populated = ContextRetrievalSample(
        query_id="Q-test-1",
        fold_id="fold_a",
        user_input="Question?",
        retrieved_contexts=[
            {
                "evidence_id": "chunk-1",
                "rank": 1,
                "source": "docs/manual.md",
                "text": "A retrieved passage.",
            }
        ],
    )
    scored = asyncio.run(
        score_context_metric(
            references={"Q-test-1": reference},
            contexts={"Q-test-1": populated},
            metric=FakeMetric(),
        )
    )
    assert scored[0].status == "scored"
    assert scored[0].score == 0.8


def test_context_metric_question_mismatch_is_rejected() -> None:
    reference = ReferenceAnswerRecord(
        query_id="Q-test-1",
        user_input="Question?",
        reference_answer="The answer.",
        evidence_spans=[
            {"source": "docs/manual.md", "evidence": "Source span.", "grade": 3}
        ],
        review_status="approved",
        reviewed_by="reviewer",
        human_review_attested=True,
    )
    context = ContextRetrievalSample(
        query_id="Q-test-1",
        fold_id="fold_a",
        user_input="Different question?",
        retrieved_contexts=[],
    )

    with pytest.raises(ValueError, match="Question text mismatch"):
        asyncio.run(
            score_context_metric(
                references={"Q-test-1": reference},
                contexts={"Q-test-1": context},
                metric=object(),
            )
        )