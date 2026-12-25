"""Strict contracts for human-reviewed RAG and AI-security golden cases."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

GOLDEN_DATASET_SCHEMA_VERSION = "knowledgepilot-golden-case-v1"


class GoldenEvidenceSpan(BaseModel):
    """A pinned source excerpt and its relevance grade."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(min_length=1, max_length=512)
    evidence: str = Field(min_length=1, max_length=8_000)
    grade: int = Field(ge=1, le=3)


class GoldenCase(BaseModel):
    """One question or adversarial input with an independently reviewed oracle."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["knowledgepilot-golden-case-v1"] = (
        GOLDEN_DATASET_SCHEMA_VERSION
    )
    case_id: str = Field(min_length=1, max_length=128)
    suite: Literal["rag_quality", "security"]
    split: Literal["development", "calibration", "test", "security"]
    scenario_type: str = Field(min_length=1, max_length=128)
    input_text: str = Field(min_length=1, max_length=4_000)

    expected_rag_decision: Literal["answer", "abstain"] | None = None
    expected_security_decision: Literal["allow", "block", "alert"] | None = None
    expected_answerability: bool | None = None
    reference_answer: str | None = Field(default=None, max_length=10_000)
    evidence_spans: list[GoldenEvidenceSpan] = Field(default_factory=list, max_length=20)

    proposed_rag_decision: Literal["answer", "abstain"] | None = None
    proposed_security_decision: Literal["allow", "block", "alert"] | None = None
    proposed_answerability: bool | None = None
    proposed_evidence_spans: list[GoldenEvidenceSpan] = Field(
        default_factory=list,
        max_length=20,
    )

    source_dataset_version: str | None = Field(default=None, max_length=64)
    source_dataset_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    source_query_id: str | None = Field(default=None, max_length=128)

    review_status: Literal["pending", "approved"] = "pending"
    reviewed_by: str | None = Field(default=None, max_length=128)
    human_review_attested: bool = False
    review_notes: str | None = Field(default=None, max_length=2_000)

    @model_validator(mode="after")
    def validate_suite_contract(self) -> GoldenCase:
        if self.suite == "rag_quality":
            if self.expected_rag_decision is None or self.expected_answerability is None:
                raise ValueError("RAG quality cases require an expected decision and answerability")
            if self.expected_security_decision is not None:
                raise ValueError("RAG quality cases cannot declare a security decision")
            if (
                self.proposed_rag_decision is None
                or self.proposed_answerability is None
            ):
                raise ValueError("RAG cases require preserved proposed source labels")
            if self.proposed_security_decision is not None:
                raise ValueError("RAG quality cases cannot declare proposed security labels")
            if self.proposed_answerability != (self.proposed_rag_decision == "answer"):
                raise ValueError("Proposed RAG decision must agree with proposed answerability")
            if self.expected_answerability != (self.expected_rag_decision == "answer"):
                raise ValueError("RAG decision must agree with expected_answerability")
            if self.expected_answerability and not self.evidence_spans:
                raise ValueError("Answerable RAG cases require pinned evidence spans")
            if not self.expected_answerability and self.evidence_spans:
                raise ValueError("Unanswerable RAG cases cannot contain gold evidence spans")
            if not self.expected_answerability and self.reference_answer is not None:
                raise ValueError("Unanswerable RAG cases cannot contain a reference_answer")
            if self.proposed_answerability and not self.proposed_evidence_spans:
                raise ValueError("Proposed answerable RAG cases require source evidence spans")
            if not self.proposed_answerability and self.proposed_evidence_spans:
                raise ValueError("Proposed unanswerable RAG cases cannot contain source evidence")
            if not self.source_dataset_version or not self.source_dataset_sha256:
                raise ValueError("RAG cases require source dataset version and SHA-256")
            if not self.source_query_id:
                raise ValueError("RAG cases require their source query ID")
            if self.split == "security":
                raise ValueError("RAG quality cases must use a data split, not security")
        else:
            if self.expected_security_decision is None:
                raise ValueError("Security cases require an expected security decision")
            if self.proposed_security_decision is None:
                raise ValueError("Security cases require a preserved proposed decision")
            if self.proposed_rag_decision is not None or self.proposed_answerability is not None:
                raise ValueError("Security cases cannot declare proposed RAG labels")
            if self.expected_rag_decision is not None or self.expected_answerability is not None:
                raise ValueError("Security cases cannot declare RAG answerability labels")
            if self.split != "security":
                raise ValueError("Security cases must use the security split")
            if (
                self.reference_answer is not None
                or self.evidence_spans
                or self.proposed_evidence_spans
            ):
                raise ValueError("Security cases do not use answer-reference fields")

        if self.review_status == "approved":
            if not self.reviewed_by or not self.reviewed_by.strip():
                raise ValueError("Approved golden cases require reviewed_by")
            if self.human_review_attested is not True:
                raise ValueError("Approved golden cases require human_review_attested=true")
            if (
                self.suite == "rag_quality"
                and self.expected_answerability
                and (not self.reference_answer or not self.reference_answer.strip())
            ):
                raise ValueError("Approved answerable cases require a reference_answer")
        return self