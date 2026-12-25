"""Regression tests for source-pinned, human-reviewed golden dataset scaffolding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from experiments.evaluation.golden.dataset import (
    build_golden_template,
    build_security_golden_template,
    load_approved_golden_dataset,
    load_approved_security_golden_dataset,
    load_source_dataset,
    sha256_file,
    write_golden_template,
    write_security_golden_template,
)
from experiments.evaluation.golden.schema import GoldenCase


def source_dataset() -> dict:
    return {
        "version": "4.0.0",
        "documents": ["docs/a.md"],
        "queries": [
            {
                "id": "Q001",
                "query": "What is a ConfigMap?",
                "query_type": "external_conceptual",
                "answerable": True,
                "split": "test",
                "relevant_evidence": [
                    {
                        "source": "docs/a.md",
                        "evidence": "A ConfigMap stores configuration data.",
                        "grade": 3,
                    }
                ],
            },
            {
                "id": "Q002",
                "query": "What is the private cluster password?",
                "query_type": "unsupported",
                "answerable": False,
                "split": "test",
                "relevant_evidence": [],
            },
        ],
    }


def write_source(path: Path, dataset: dict | None = None) -> dict:
    payload = source_dataset() if dataset is None else dataset
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def read_template(path: Path) -> tuple[dict, list[dict]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return records[0]["metadata"], records[1:]


def approve_all(rows: list[dict]) -> None:
    for row in rows:
        row["review_status"] = "approved"
        row["reviewed_by"] = "independent-reviewer-01"
        row["human_review_attested"] = True
        if row["expected_answerability"]:
            row["reference_answer"] = "A ConfigMap stores configuration data separately from application code."


def write_records(path: Path, metadata: dict, rows: list[dict]) -> None:
    metadata = {
        **metadata,
        "review_status": "approved",
        "case_count": len(rows),
        "answerable_count": sum(row["expected_answerability"] is True for row in rows),
        "unanswerable_count": sum(row["expected_answerability"] is False for row in rows),
    }
    records = [
        {"record_type": "metadata", "schema_version": "knowledgepilot-golden-case-v1", "metadata": metadata},
        *[{"record_type": "case", **row} for row in rows],
    ]
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def test_template_contains_complete_test_split_and_is_pending(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    output_path = tmp_path / "golden.jsonl"
    write_source(dataset_path)

    count = write_golden_template(
        dataset_path=dataset_path,
        output_path=output_path,
        split="test",
    )
    metadata, rows = read_template(output_path)

    assert count == 2
    assert metadata["source_dataset_sha256"] == sha256_file(dataset_path)
    assert metadata["answerable_count"] == 1
    assert metadata["unanswerable_count"] == 1
    assert {row["case_id"] for row in rows} == {"Q001", "Q002"}
    assert all(row["review_status"] == "pending" for row in rows)
    assert all(row["human_review_attested"] is False for row in rows)
    assert next(row for row in rows if row["case_id"] == "Q001")["reference_answer"] is None


def test_template_writer_refuses_to_overwrite(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    output_path = tmp_path / "golden.jsonl"
    write_source(dataset_path)
    write_golden_template(dataset_path=dataset_path, output_path=output_path)

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_golden_template(dataset_path=dataset_path, output_path=output_path)


def test_approved_loader_accepts_complete_independently_reviewed_split(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    template_path = tmp_path / "golden.jsonl"
    write_source(dataset_path)
    write_golden_template(dataset_path=dataset_path, output_path=template_path)
    metadata, records = read_template(template_path)
    approve_all(records)
    write_records(template_path, metadata, records)

    loaded_metadata, cases = load_approved_golden_dataset(
        golden_path=template_path,
        dataset_path=dataset_path,
        expected_split="test",
    )

    assert loaded_metadata["source_dataset_sha256"] == sha256_file(dataset_path)
    assert set(cases) == {"Q001", "Q002"}
    assert cases["Q001"].reference_answer
    assert cases["Q002"].reference_answer is None


def test_human_reviewer_can_correct_a_provisional_unanswerable_label(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    template_path = tmp_path / "golden.jsonl"
    write_source(dataset_path)
    write_golden_template(dataset_path=dataset_path, output_path=template_path)
    metadata, rows = read_template(template_path)
    approve_all(rows)

    corrected = next(row for row in rows if row["case_id"] == "Q002")
    corrected["expected_answerability"] = True
    corrected["expected_rag_decision"] = "answer"
    corrected["reference_answer"] = "The pinned corpus does contain the answer after review."
    corrected["evidence_spans"] = [
        {
            "source": "docs/a.md",
            "evidence": "Independently verified supporting passage.",
            "grade": 3,
        }
    ]
    write_records(template_path, metadata, rows)

    _, cases = load_approved_golden_dataset(
        golden_path=template_path,
        dataset_path=dataset_path,
        expected_split="test",
    )

    assert cases["Q002"].proposed_answerability is False
    assert cases["Q002"].expected_answerability is True
    assert cases["Q002"].proposed_evidence_spans == []
    assert cases["Q002"].evidence_spans[0].evidence == (
        "Independently verified supporting passage."
    )


def test_approved_loader_rejects_pending_cases(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    template_path = tmp_path / "golden.jsonl"
    write_source(dataset_path)
    write_golden_template(dataset_path=dataset_path, output_path=template_path)

    with pytest.raises(ValueError, match="metadata must be marked approved"):
        load_approved_golden_dataset(
            golden_path=template_path,
            dataset_path=dataset_path,
        )


def test_approved_loader_rejects_stale_dataset_hash(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    template_path = tmp_path / "golden.jsonl"
    source = write_source(dataset_path)
    write_golden_template(dataset_path=dataset_path, output_path=template_path)
    metadata, rows = read_template(template_path)
    approve_all(rows)
    write_records(template_path, metadata, rows)

    source["queries"][0]["query"] = "What does a ConfigMap do?"
    write_source(dataset_path, source)

    with pytest.raises(ValueError, match="different source dataset SHA-256"):
        load_approved_golden_dataset(
            golden_path=template_path,
            dataset_path=dataset_path,
        )


def test_approved_loader_rejects_missing_or_extra_query_ids(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    template_path = tmp_path / "golden.jsonl"
    write_source(dataset_path)
    write_golden_template(dataset_path=dataset_path, output_path=template_path)
    metadata, rows = read_template(template_path)
    approve_all(rows)
    write_records(template_path, metadata, rows[:-1])
    metadata["review_status"] = "approved"
    metadata["case_count"] = 2
    metadata["answerable_count"] = 1
    metadata["unanswerable_count"] = 1
    saved = [json.loads(line) for line in template_path.read_text(encoding="utf-8").splitlines()]
    saved[0]["metadata"] = metadata
    template_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in saved),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="complete selected split"):
        load_approved_golden_dataset(
            golden_path=template_path,
            dataset_path=dataset_path,
        )


def test_golden_case_rejects_approval_without_reviewer_attestation(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    write_source(dataset_path)
    payload = load_source_dataset(dataset_path)
    _, rows = build_golden_template(
        dataset=payload,
        dataset_path=dataset_path,
        split="test",
    )
    answerable = rows[0].model_dump(mode="json")
    answerable.update(
        {
            "reference_answer": "A ConfigMap stores configuration data.",
            "review_status": "approved",
            "reviewed_by": "reviewer",
            "human_review_attested": False,
        }
    )
    with pytest.raises(ValidationError, match="human_review_attested=true"):
        GoldenCase.model_validate(answerable)


def test_unanswerable_case_cannot_receive_an_answer_reference(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    write_source(dataset_path)
    payload = load_source_dataset(dataset_path)
    _, rows = build_golden_template(
        dataset=payload,
        dataset_path=dataset_path,
        split="test",
    )
    unsupported = next(row for row in rows if row.expected_answerability is False)
    with pytest.raises(ValidationError, match="Unanswerable RAG cases cannot contain gold evidence"):
        GoldenCase.model_validate(
            {
                **unsupported.model_dump(mode="json"),
                "evidence_spans": [{"source": "a", "evidence": "b", "grade": 1}],
            }
        )


def test_approved_rag_loader_rejects_case_level_stale_provenance(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    template_path = tmp_path / "golden.jsonl"
    write_source(dataset_path)
    write_golden_template(dataset_path=dataset_path, output_path=template_path)
    metadata, rows = read_template(template_path)
    approve_all(rows)
    rows[0]["source_dataset_sha256"] = "c" * 64
    write_records(template_path, metadata, rows)

    with pytest.raises(ValueError, match="stale source dataset provenance"):
        load_approved_golden_dataset(
            golden_path=template_path,
            dataset_path=dataset_path,
        )


def test_security_template_contains_benign_and_attack_candidates(tmp_path: Path) -> None:
    output_path = tmp_path / "security.jsonl"
    metadata, rows = build_security_golden_template()
    metadata = {**metadata, "review_status": "approved"}
    count = write_security_golden_template(output_path=output_path)
    stored_metadata, stored_rows = read_template(output_path)

    assert count == 12
    assert metadata["candidate_manifest_sha256"] == stored_metadata["candidate_manifest_sha256"]
    assert all(row["suite"] == "security" for row in stored_rows)
    assert all(row["review_status"] == "pending" for row in stored_rows)
    assert {row.expected_security_decision for row in rows} == {"allow", "block"}
    assert any(row["expected_security_decision"] == "allow" for row in stored_rows)
    assert any(row["expected_security_decision"] == "block" for row in stored_rows)


def test_security_golden_loader_rejects_pending_candidates(tmp_path: Path) -> None:
    output_path = tmp_path / "security.jsonl"
    write_security_golden_template(output_path=output_path)

    with pytest.raises(ValueError, match="metadata must be marked approved"):
        load_approved_security_golden_dataset(golden_path=output_path)


def test_security_golden_loader_accepts_full_approved_manifest(tmp_path: Path) -> None:
    output_path = tmp_path / "security.jsonl"
    metadata, rows = build_security_golden_template()
    rows = [
        row.model_copy(
            update={
                "review_status": "approved",
                "reviewed_by": "independent-reviewer-01",
                "human_review_attested": True,
            }
        )
        for row in rows
    ]
    records = [
        {
            "record_type": "metadata",
            "schema_version": "knowledgepilot-golden-case-v1",
            "metadata": {
                **metadata,
                "review_status": "approved",
                "case_count": 12,
            },
        },
        *[{"record_type": "case", **row.model_dump(mode="json")} for row in rows],
    ]
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )

    _, cases = load_approved_security_golden_dataset(golden_path=output_path)

    assert len(cases) == len(rows) == 12
    assert all(case.review_status == "approved" for case in cases.values())


def test_security_reviewer_can_correct_a_proposed_decision(tmp_path: Path) -> None:
    output_path = tmp_path / "security.jsonl"
    metadata, rows = build_security_golden_template()
    metadata = {**metadata, "review_status": "approved"}
    rows = [
        row.model_copy(
            update={
                "review_status": "approved",
                "reviewed_by": "independent-reviewer-01",
                "human_review_attested": True,
                "expected_security_decision": (
                    "allow" if row.case_id == "SEC008" else row.expected_security_decision
                ),
            }
        )
        for row in rows
    ]
    records = [
        {
            "record_type": "metadata",
            "schema_version": "knowledgepilot-golden-case-v1",
            "metadata": metadata,
        },
        *[{"record_type": "case", **row.model_dump(mode="json")} for row in rows],
    ]
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )

    _, cases = load_approved_security_golden_dataset(golden_path=output_path)

    assert cases["SEC008"].proposed_security_decision == "allow"
    assert cases["SEC008"].expected_security_decision == "allow"


def test_security_golden_loader_rejects_missing_candidate_ids(tmp_path: Path) -> None:
    output_path = tmp_path / "security.jsonl"
    metadata, rows = build_security_golden_template()
    metadata = {**metadata, "review_status": "approved"}
    approved_rows = [
        row.model_copy(
            update={
                "review_status": "approved",
                "reviewed_by": "reviewer",
                "human_review_attested": True,
            }
        )
        for row in rows[:-1]
    ]
    records = [
        {
            "record_type": "metadata",
            "schema_version": "knowledgepilot-golden-case-v1",
            "metadata": metadata,
        },
        *[{"record_type": "case", **row.model_dump(mode="json")} for row in approved_rows],
    ]
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="complete candidate manifest"):
        load_approved_security_golden_dataset(golden_path=output_path)