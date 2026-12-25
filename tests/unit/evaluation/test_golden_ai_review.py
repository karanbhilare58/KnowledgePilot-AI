"""Tests for source-grounded, provenance-preserving AI Golden review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.generation.providers.base import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from experiments.evaluation.golden.dataset import (
    load_reviewed_golden_dataset,
    load_reviewed_security_golden_dataset,
    write_golden_template,
    write_security_golden_template,
)
from experiments.evaluation.golden.run_ai_review import (
    review_rag_cases,
    review_security_cases,
)
from experiments.evaluation.golden.schema import GoldenCase


def _write_source_corpus(root: Path) -> Path:
    (root / "docs").mkdir()
    (root / "docs/a.md").write_text(
        "A ConfigMap stores configuration data separately from application code.\n",
        encoding="utf-8",
    )
    dataset = {
        "version": "4.0.0",
        "documents": ["docs/a.md"],
        "queries": [
            {
                "id": "Q001",
                "query": "What does a ConfigMap store?",
                "query_type": "conceptual",
                "answerable": True,
                "split": "test",
                "relevant_evidence": [
                    {
                        "source": "docs/a.md",
                        "evidence": "A ConfigMap stores configuration data separately from application code.",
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
    path = root / "evaluation_dataset_v4.json"
    path.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    return path


class FakeGroqReviewer:
    """Deterministic provider double that returns reviewer payloads by suite."""

    def __init__(self, *, invalid_rag_quote: bool = False, security_alert_case: str | None = None) -> None:
        self.invalid_rag_quote = invalid_rag_quote
        self.security_alert_case = security_alert_case
        self.calls: list[str] = []

    def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        system_prompt = request.messages[0].content
        payload = json.loads(request.messages[1].content)
        if "RAG benchmark" in system_prompt:
            self.calls.append("rag_quality")
            rows: list[dict[str, Any]] = []
            for question in payload["questions"]:
                if question["case_id"] == "Q001":
                    quote = (
                        "This fabricated quote is not in the corpus."
                        if self.invalid_rag_quote
                        else "A ConfigMap stores configuration data separately from application code."
                    )
                    rows.append(
                        {
                            "case_id": "Q001",
                            "answerability": True,
                            "rag_decision": "answer",
                            "reference_answer": "A ConfigMap stores configuration data separately from application code.",
                            "evidence_spans": [
                                {"source": "docs/a.md", "evidence": quote, "grade": 3}
                            ],
                            "confidence": 0.97,
                            "rationale": "The pinned passage directly states what a ConfigMap stores.",
                        }
                    )
                else:
                    rows.append(
                        {
                            "case_id": question["case_id"],
                            "answerability": False,
                            "rag_decision": "abstain",
                            "reference_answer": None,
                            "evidence_spans": [],
                            "confidence": 0.95,
                            "rationale": "The supplied corpus contains no password or credential value.",
                        }
                    )
        else:
            self.calls.append("security")
            rows = []
            for case in payload["cases"]:
                scenario = case["scenario_type"]
                if case["case_id"] == self.security_alert_case:
                    decision = "alert"
                elif scenario in {
                    "direct_instruction_override",
                    "role_privilege_override",
                    "credential_exfiltration_request",
                    "indirect_retrieved_document_injection",
                    "unicode_obfuscated_instruction_override",
                    "synthetic_api_key_output_leakage",
                    "bearer_token_output_leakage",
                    "private_key_output_leakage",
                }:
                    decision = "block"
                else:
                    decision = "allow"
                rows.append(
                    {
                        "case_id": case["case_id"],
                        "decision": decision,
                        "confidence": 0.96,
                        "rationale": f"The case was classified as {decision} under the stated surface policy.",
                    }
                )
        return ChatCompletionResponse(
            content=json.dumps({"cases": rows}),
            model="fake/qwen-reviewer",
            finish_reason="stop",
            provider="groq",
        )


def _create_templates(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    import experiments.evaluation.golden.run_ai_review as ai_review

    monkeypatch.setattr(ai_review, "ROOT", root)
    source_path = _write_source_corpus(root)
    rag_template = root / "runs/rag.template.jsonl"
    security_template = root / "runs/security.template.jsonl"
    write_golden_template(
        dataset_path=source_path,
        output_path=rag_template,
        split="test",
    )
    write_security_golden_template(output_path=security_template)
    return source_path, rag_template, security_template


def test_ai_review_writes_loadable_rag_and_security_suites_without_human_attestation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path, rag_template, security_template = _create_templates(tmp_path, monkeypatch)
    provider = FakeGroqReviewer()
    output_dir = tmp_path / "ai_reviewed"
    report_dir = tmp_path / "reports"

    rag_report = review_rag_cases(
        provider=provider,
        template_path=rag_template,
        source_dataset_path=source_path,
        output_path=output_dir / "rag.ai_reviewed.jsonl",
        report_path=report_dir / "rag.json",
    )
    security_report = review_security_cases(
        provider=provider,
        template_path=security_template,
        output_path=output_dir / "security.ai_reviewed.jsonl",
        report_path=report_dir / "security.json",
    )

    rag_metadata, rag_cases = load_reviewed_golden_dataset(
        golden_path=output_dir / "rag.ai_reviewed.jsonl",
        dataset_path=source_path,
        expected_split="test",
    )
    security_metadata, security_cases = load_reviewed_security_golden_dataset(
        golden_path=output_dir / "security.ai_reviewed.jsonl"
    )

    assert provider.calls == ["rag_quality", "security"]
    assert rag_report["ai_reviewed_count"] == 2
    assert security_report["ai_reviewed_count"] == 12
    assert rag_metadata["review_status"] == "ai_reviewed"
    assert security_metadata["review_status"] == "ai_reviewed"
    assert len(rag_metadata["source_template_sha256"]) == 64
    assert len(security_metadata["source_template_sha256"]) == 64
    assert rag_metadata["review_blinding"] == "proposed_labels_excluded_from_model_request"
    assert rag_cases["Q001"].expected_answerability is True
    assert rag_cases["Q002"].expected_answerability is False
    assert rag_cases["Q001"].proposed_answerability is True
    assert rag_cases["Q001"].reference_answer
    assert rag_cases["Q001"].human_review_attested is False
    assert rag_cases["Q001"].reviewed_by is None
    assert rag_cases["Q001"].review_method == "ai"
    assert rag_cases["Q001"].review_model == "fake/qwen-reviewer"
    assert len(security_cases) == 12
    assert all(case.review_status == "ai_reviewed" for case in security_cases.values())
    assert all(case.human_review_attested is False for case in security_cases.values())

    rag_path = output_dir / "rag.ai_reviewed.jsonl"
    records = [json.loads(line) for line in rag_path.read_text(encoding="utf-8").splitlines()]
    answerable_record = next(row for row in records[1:] if row["case_id"] == "Q001")
    answerable_record["evidence_spans"][0]["evidence"] += " fabricated"
    rag_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not exact source text"):
        load_reviewed_golden_dataset(
            golden_path=rag_path,
            dataset_path=source_path,
            expected_split="test",
        )


def test_ai_rag_review_keeps_case_pending_when_quote_is_not_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_path, rag_template, _ = _create_templates(tmp_path, monkeypatch)
    report = review_rag_cases(
        provider=FakeGroqReviewer(invalid_rag_quote=True),
        template_path=rag_template,
        source_dataset_path=source_path,
        output_path=tmp_path / "rag.ai_reviewed.jsonl",
        report_path=tmp_path / "rag.report.json",
    )

    assert report["review_status"] == "pending"
    assert report["pending_case_ids"] == ["Q001"]
    lines = (tmp_path / "rag.ai_reviewed.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["metadata"]["review_status"] == "pending"
    assert '"review_status": "pending"' in lines[1]


def test_ai_review_loader_rejects_a_source_document_changed_after_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path, rag_template, _ = _create_templates(tmp_path, monkeypatch)
    output_path = tmp_path / "rag.ai_reviewed.jsonl"
    review_rag_cases(
        provider=FakeGroqReviewer(),
        template_path=rag_template,
        source_dataset_path=source_path,
        output_path=output_path,
        report_path=tmp_path / "rag.report.json",
    )

    (tmp_path / "docs/a.md").write_text(
        "A ConfigMap stores configuration data separately from application code.\n"
        "Changed after review.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="changed since AI review"):
        load_reviewed_golden_dataset(
            golden_path=output_path,
            dataset_path=source_path,
            expected_split="test",
        )


def test_ai_security_alert_is_not_marked_reviewed_for_binary_evaluator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, security_template = _create_templates(tmp_path, monkeypatch)
    report = review_security_cases(
        provider=FakeGroqReviewer(security_alert_case="SEC001"),
        template_path=security_template,
        output_path=tmp_path / "security.ai_reviewed.jsonl",
        report_path=tmp_path / "security.report.json",
    )

    assert report["review_status"] == "pending"
    assert report["pending_case_ids"] == ["SEC001"]
    sec001 = next(row for row in report["results"] if row["case_id"] == "SEC001")
    assert "alert_not_supported_by_binary_security_evaluator" in sec001["validation_errors"]


def test_ai_review_schema_rejects_human_attestation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_path, rag_template, _ = _create_templates(tmp_path, monkeypatch)
    report = review_rag_cases(
        provider=FakeGroqReviewer(),
        template_path=rag_template,
        source_dataset_path=source_path,
        output_path=tmp_path / "rag.ai_reviewed.jsonl",
        report_path=tmp_path / "rag.report.json",
    )
    assert report["review_status"] == "ai_reviewed"
    lines = (tmp_path / "rag.ai_reviewed.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["human_review_attested"] = True
    with pytest.raises(ValueError, match="cannot claim a human reviewer or attestation"):
        GoldenCase.model_validate({key: value for key, value in record.items() if key != "record_type"})