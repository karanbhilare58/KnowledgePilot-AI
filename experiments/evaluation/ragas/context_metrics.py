"""Review-gated reference answers and Ragas context precision/recall scoring."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from experiments.evaluation.golden.dataset import (
    load_reviewed_golden_dataset,
)
from experiments.evaluation.golden.dataset import (
    sha256_file as golden_sha256_file,
)

REFERENCE_ANSWER_SCHEMA_VERSION = "ragas-reference-answer-v1"
CONTEXT_INPUT_SCHEMA_VERSION = "ragas-context-input-v1"


class ReferenceEvidenceSpan(BaseModel):
    """One exact evidence label copied from the pinned retrieval dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    grade: int = Field(ge=1, le=3)


class ReferenceAnswerRecord(BaseModel):
    """Source-grounded reference answer with explicit review provenance."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["ragas-reference-answer-v1"] = (
        REFERENCE_ANSWER_SCHEMA_VERSION
    )
    query_id: str = Field(min_length=1)
    user_input: str = Field(min_length=1, max_length=2_000)
    reference_answer: str | None = Field(default=None, max_length=10_000)
    evidence_spans: list[ReferenceEvidenceSpan] = Field(min_length=1)
    review_status: Literal["pending", "ai_reviewed", "approved"] = "pending"
    reviewed_by: str | None = Field(default=None, max_length=128)
    human_review_attested: bool = False
    review_method: Literal["ai", "human"] | None = None
    review_model: str | None = Field(default=None, max_length=128)
    review_prompt_version: str | None = Field(default=None, max_length=64)
    review_prompt_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    review_timestamp: datetime | None = None
    review_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    review_rationale: str | None = Field(default=None, max_length=4_000)

    @model_validator(mode="after")
    def validate_approval(self) -> ReferenceAnswerRecord:
        if self.review_status == "approved":
            if not self.reference_answer or not self.reference_answer.strip():
                raise ValueError("Approved reference answers require non-empty reference_answer")
            if not self.reviewed_by or not self.reviewed_by.strip():
                raise ValueError("Approved reference answers require reviewed_by")
            if self.human_review_attested is not True:
                raise ValueError("Approved reference answers require human_review_attested=true")
            if self.review_method not in {None, "human"}:
                raise ValueError("Human-approved reference answers cannot declare an AI review method")
        elif self.review_status == "ai_reviewed":
            if not self.reference_answer or not self.reference_answer.strip():
                raise ValueError("AI-reviewed reference answers require non-empty reference_answer")
            if self.review_method != "ai":
                raise ValueError("AI-reviewed reference answers require review_method='ai'")
            if self.reviewed_by is not None or self.human_review_attested is not False:
                raise ValueError("AI-reviewed references cannot claim human reviewer attestation")
            if not all(
                (
                    self.review_model,
                    self.review_prompt_version,
                    self.review_prompt_sha256,
                    self.review_timestamp,
                    self.review_confidence is not None,
                    self.review_rationale,
                )
            ):
                raise ValueError("AI-reviewed references require complete model and prompt provenance")
        return self


class RetrievedContext(BaseModel):
    """One passage actually returned by the evaluator's retriever."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(min_length=1)
    rank: int = Field(ge=1)
    source: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    text: str = Field(min_length=1)


class ContextRetrievalSample(BaseModel):
    """Question and retrieved contexts, exported independently of answer status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["ragas-context-input-v1"] = CONTEXT_INPUT_SCHEMA_VERSION
    query_id: str = Field(min_length=1)
    fold_id: str = Field(min_length=1)
    user_input: str = Field(min_length=1, max_length=2_000)
    retrieved_contexts: list[RetrievedContext] = Field(max_length=10)


class ContextMetric(Protocol):
    """Minimal protocol implemented by Ragas ContextPrecision and ContextRecall."""

    async def ascore(
        self,
        user_input: str,
        reference: str,
        retrieved_contexts: list[str],
    ) -> object:
        """Return a Ragas metric result containing a numeric ``value``."""


class RetrievalHitLike(Protocol):
    """Structural view of one ranked retrieval result."""

    chunk_id: str
    rank: int
    filename: str
    page_number: int | None
    text: str
    metadata: Mapping[str, Any]


class RetrievalResponseLike(Protocol):
    """Structural view of the retrieval result passed to answer generation."""

    query: str
    results: Sequence[RetrievalHitLike]


class ContextMetricScore(BaseModel):
    """One precision or recall score; errors and empty context are explicit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str
    status: Literal["scored", "error", "invalid_score", "no_retrieved_context"]
    score: float | None = None
    error_type: str | None = None


def sha256_file(path: Path) -> str:
    """Return a stable digest of the exact dataset/reference file bytes."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_context_retrieval_sample(
    *,
    query_id: str,
    fold_id: str,
    retrieval: RetrievalResponseLike,
    max_passages: int = 10,
) -> ContextRetrievalSample:
    """Copy exact ranked top-k passages, including queries that later abstain."""

    if not 1 <= max_passages <= 10:
        raise ValueError("max_passages must be between 1 and 10")
    contexts = [
        RetrievedContext(
            evidence_id=hit.chunk_id,
            rank=hit.rank,
            source=hit.metadata.get("source_path") or hit.filename,
            page_number=hit.page_number,
            text=hit.text,
        )
        for hit in sorted(retrieval.results, key=lambda item: item.rank)[:max_passages]
        if hit.text.strip()
    ]
    return ContextRetrievalSample(
        query_id=query_id,
        fold_id=fold_id,
        user_input=retrieval.query,
        retrieved_contexts=contexts,
    )


def load_source_dataset(path: Path) -> dict[str, Any]:
    """Load the v4 source dataset and validate IDs, labels, and source spans."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != "4.0.0":
        raise ValueError("Context metrics require retrieval evaluation dataset v4.0.0")
    if not isinstance(payload.get("queries"), list) or not isinstance(
        payload.get("documents"), list
    ):
        raise TypeError("Evaluation dataset must contain documents and queries")
    query_ids: set[str] = set()
    for query in payload["queries"]:
        query_id = query.get("id")
        if not isinstance(query_id, str) or not query_id or query_id in query_ids:
            raise ValueError(f"Missing or duplicate query ID: {query_id!r}")
        query_ids.add(query_id)
        if not isinstance(query.get("query"), str) or not query["query"].strip():
            raise ValueError(f"Question text is missing for {query_id}")
        if query.get("split") not in {"development", "calibration", "test"}:
            raise ValueError(f"Invalid split for {query_id}")
        evidence = query.get("relevant_evidence", [])
        if query.get("answerable") is True and not evidence:
            raise ValueError(f"Answerable query {query_id} has no evidence spans")
        if query.get("answerable") is False and evidence:
            raise ValueError(f"Unanswerable query {query_id} must not have evidence spans")
    return payload


def build_reference_answer_template(
    dataset: dict[str, Any],
    *,
    dataset_path: Path,
    split: Literal["calibration", "test"] = "test",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build blank human-review rows; never synthesize reference answer text."""

    rows = [
        {
            "schema_version": REFERENCE_ANSWER_SCHEMA_VERSION,
            "query_id": query["id"],
            "user_input": query["query"],
            "reference_answer": None,
            "evidence_spans": query["relevant_evidence"],
            "review_status": "pending",
            "reviewed_by": None,
            "human_review_attested": False,
        }
        for query in dataset["queries"]
        if query["split"] == split and query["answerable"] is True
    ]
    if not rows:
        raise ValueError(f"No answerable {split} queries exist in the source dataset")
    header = {
        "record_type": "metadata",
        "schema_version": REFERENCE_ANSWER_SCHEMA_VERSION,
        "metadata": {
            "source_dataset_version": dataset["version"],
            "source_dataset_path": dataset_path.as_posix(),
            "source_dataset_sha256": sha256_file(dataset_path),
            "split": split,
            "reference_answer_count": len(rows),
            "instruction": (
                "Fill reference_answer from the pinned source document and cited "
                "evidence spans. After an independent human source review, set "
                "review_status=approved, reviewed_by, and human_review_attested=true."
            ),
        },
    }
    return header, rows


def write_reference_answer_template(
    *,
    dataset_path: Path,
    output_path: Path,
    split: Literal["calibration", "test"] = "test",
) -> int:
    """Write one metadata header and pending records as newline-delimited JSON."""

    dataset = load_source_dataset(dataset_path)
    header, rows = build_reference_answer_template(
        dataset,
        dataset_path=dataset_path,
        split=split,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(
            f"Reference-answer template already exists; refusing to overwrite: {output_path}"
        )
    lines = [header, *rows]
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lines),
        encoding="utf-8",
    )
    return len(rows)


def load_approved_reference_answers(
    *,
    reference_path: Path,
    dataset_path: Path,
    expected_split: str = "test",
) -> tuple[dict[str, Any], dict[str, ReferenceAnswerRecord]]:
    """Load only reviewed references and require exact question/qrel alignment."""

    dataset = load_source_dataset(dataset_path)
    source_hash = sha256_file(dataset_path)
    with reference_path.open(encoding="utf-8") as handle:
        try:
            header = json.loads(handle.readline())
        except json.JSONDecodeError as exc:
            raise ValueError("Reference-answer file has an invalid metadata header") from exc
        if (
            not isinstance(header, dict)
            or header.get("record_type") != "metadata"
            or header.get("schema_version") != REFERENCE_ANSWER_SCHEMA_VERSION
        ):
            raise ValueError("Unsupported reference-answer metadata header")
        metadata = header.get("metadata")
        if not isinstance(metadata, dict):
            raise TypeError("Reference-answer metadata must be an object")
        if metadata.get("source_dataset_version") != dataset["version"]:
            raise ValueError("Reference answers target a different source dataset version")
        if metadata.get("source_dataset_sha256") != source_hash:
            raise ValueError("Reference answers are stale: source dataset hash changed")
        if metadata.get("split") != expected_split:
            raise ValueError(f"Expected {expected_split!r} reference answers")

        source_queries = {item["id"]: item for item in dataset["queries"]}
        approved: dict[str, ReferenceAnswerRecord] = {}
        seen: set[str] = set()
        pending: list[str] = []
        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise TypeError("Reference answer row must be an object")
                record = ReferenceAnswerRecord.model_validate(raw)
            except Exception as exc:
                raise ValueError(
                    f"Invalid reference answer at line {line_number}: {type(exc).__name__}"
                ) from exc
            if record.query_id in seen:
                raise ValueError(f"Duplicate reference answer query ID: {record.query_id}")
            seen.add(record.query_id)
            source_query = source_queries.get(record.query_id)
            if source_query is None:
                raise ValueError(f"Unknown reference answer query ID: {record.query_id}")
            if source_query["answerable"] is not True:
                raise ValueError(f"Reference answer {record.query_id} is not answerable")
            if source_query["split"] != expected_split:
                raise ValueError(f"Reference answer {record.query_id} is outside {expected_split}")
            if record.user_input != source_query["query"]:
                raise ValueError(f"Question text mismatch for {record.query_id}")
            expected_spans = [
                ReferenceEvidenceSpan.model_validate(item)
                for item in source_query["relevant_evidence"]
            ]
            if record.evidence_spans != expected_spans:
                raise ValueError(f"Evidence span mismatch for {record.query_id}")
            if record.review_status == "pending":
                pending.append(record.query_id)
                continue
            approved[record.query_id] = record

    if pending:
        raise ValueError(
            "Reference answers must be human-reviewed before scoring; pending IDs: "
            + ", ".join(pending)
        )
    expected_ids = {
        item["id"]
        for item in source_queries.values()
        if item["split"] == expected_split and item["answerable"] is True
    }
    missing_ids = expected_ids - seen
    if missing_ids:
        raise ValueError(
            "Reference-answer set is incomplete for the selected split; missing IDs: "
            + ", ".join(sorted(missing_ids))
        )
    if not approved:
        raise ValueError("Reference-answer file contains no approved reference answers")
    return metadata, approved


def load_reviewed_golden_reference_answers(
    *,
    golden_path: Path,
    dataset_path: Path,
    expected_split: Literal["calibration", "test"] = "test",
) -> tuple[dict[str, Any], dict[str, ReferenceAnswerRecord]]:
    """Adapt an AI-reviewed or legacy human-approved Golden Dataset to Ragas.

    Unlike the legacy Ragas reference-file loader, this path uses reviewer-
    reviewed answerability and evidence labels. AI-generated references retain
    their model/prompt provenance and are never marked as human-attested. The
    original proposed labels remain preserved and are checked by the Golden loader.
    """

    golden_metadata, cases = load_reviewed_golden_dataset(
        golden_path=golden_path,
        dataset_path=dataset_path,
        expected_split=expected_split,
    )
    source_metadata = {
        "source_dataset_version": golden_metadata["source_dataset_version"],
        "source_dataset_sha256": golden_metadata["source_dataset_sha256"],
        "split": expected_split,
        "reference_source": "knowledgepilot-golden-dataset",
        "golden_schema_version": "knowledgepilot-golden-case-v1",
        "golden_dataset_sha256": golden_sha256_file(golden_path),
        "golden_case_count": len(cases),
        "golden_answerable_count": sum(
            case.expected_answerability is True for case in cases.values()
        ),
        "golden_unanswerable_count": sum(
            case.expected_answerability is False for case in cases.values()
        ),
        "review_status": golden_metadata["review_status"],
        "review_method": golden_metadata.get("review_method", "human"),
        "review_model": golden_metadata.get("review_model"),
        "review_prompt_version": golden_metadata.get("review_prompt_version"),
        "review_prompt_sha256": golden_metadata.get("review_prompt_sha256"),
        "source_template_sha256": golden_metadata.get("source_template_sha256"),
        "review_timestamp": golden_metadata.get("review_timestamp"),
        "review_blinding": golden_metadata.get("review_blinding"),
        "review_execution_note": golden_metadata.get("review_execution_note"),
        "ai_review_warning": golden_metadata.get("ai_review_warning"),
    }
    references: dict[str, ReferenceAnswerRecord] = {}
    for case_id, case in cases.items():
        if case.expected_answerability is not True:
            continue
        references[case_id] = ReferenceAnswerRecord(
            query_id=case_id,
            user_input=case.input_text,
            reference_answer=case.reference_answer,
            evidence_spans=[
                ReferenceEvidenceSpan(
                    source=span.source,
                    evidence=span.evidence,
                    grade=span.grade,
                )
                for span in case.evidence_spans
            ],
            review_status=case.review_status,
            reviewed_by=case.reviewed_by,
            human_review_attested=case.human_review_attested,
            review_method=case.review_method,
            review_model=case.review_model,
            review_prompt_version=case.review_prompt_version,
            review_prompt_sha256=case.review_prompt_sha256,
            review_timestamp=case.review_timestamp,
            review_confidence=case.review_confidence,
            review_rationale=case.review_rationale,
        )
    if not references:
        raise ValueError("Reviewed Golden Dataset contains no answerable reference cases")
    return source_metadata, references


def load_approved_golden_reference_answers(
    *,
    golden_path: Path,
    dataset_path: Path,
    expected_split: Literal["calibration", "test"] = "test",
) -> tuple[dict[str, Any], dict[str, ReferenceAnswerRecord]]:
    """Backward-compatible alias for the reviewed Golden Dataset adapter."""

    return load_reviewed_golden_reference_answers(
        golden_path=golden_path,
        dataset_path=dataset_path,
        expected_split=expected_split,
    )


def load_context_retrieval_inputs(
    path: Path,
) -> tuple[dict[str, Any], dict[str, ContextRetrievalSample]]:
    """Load actual retrieval passages exported by the generation evaluator."""

    with path.open(encoding="utf-8") as handle:
        try:
            header = json.loads(handle.readline())
        except json.JSONDecodeError as exc:
            raise ValueError("Context input file has an invalid metadata header") from exc
        if (
            not isinstance(header, dict)
            or header.get("record_type") != "metadata"
            or header.get("schema_version") != CONTEXT_INPUT_SCHEMA_VERSION
        ):
            raise ValueError("Unsupported context-retrieval metadata header")
        metadata = header.get("metadata")
        if not isinstance(metadata, dict):
            raise TypeError("Context-retrieval metadata must be an object")

        samples: dict[str, ContextRetrievalSample] = {}
        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict) or raw.pop("record_type", None) != "sample":
                    raise ValueError("Expected a context sample record")
                sample = ContextRetrievalSample.model_validate(raw)
            except Exception as exc:
                raise ValueError(
                    f"Invalid context sample at line {line_number}: {type(exc).__name__}"
                ) from exc
            if sample.query_id in samples:
                raise ValueError(f"Duplicate context retrieval query ID: {sample.query_id}")
            samples[sample.query_id] = sample
    return metadata, samples


def merge_context_retrieval_inputs(
    paths: Sequence[Path],
) -> tuple[dict[str, Any], dict[str, ContextRetrievalSample]]:
    """Merge fold exports while rejecting incompatible runs and duplicate query IDs."""

    if not paths:
        raise ValueError("At least one context-retrieval export is required")
    merged: dict[str, ContextRetrievalSample] = {}
    run_metadata: list[dict[str, Any]] = []
    shared_fields = (
        "dataset_sha256",
        "dataset_version",
        "split",
        "embedding_model",
        "retriever",
        "chunk_size",
        "chunk_overlap",
        "top_k",
    )
    first_metadata: dict[str, Any] | None = None
    fold_ids: list[str] = []
    expected_test_query_ids: set[str] | None = None
    for path in paths:
        metadata, samples = load_context_retrieval_inputs(path)
        if first_metadata is None:
            first_metadata = metadata
        else:
            for field in shared_fields:
                if field in first_metadata and metadata.get(field) != first_metadata[field]:
                    raise ValueError(
                        f"Context-retrieval exports disagree on {field}; cannot merge folds"
                    )
        current_expected = metadata.get("expected_test_query_ids")
        if current_expected is not None:
            if not isinstance(current_expected, list) or not all(
                isinstance(item, str) and item for item in current_expected
            ):
                raise ValueError("expected_test_query_ids metadata must be a string list")
            current_expected_set = set(current_expected)
            if expected_test_query_ids is None:
                expected_test_query_ids = current_expected_set
            elif current_expected_set != expected_test_query_ids:
                raise ValueError("Context-retrieval exports declare different expected test query IDs")
        current_fold_ids = metadata.get("fold_ids")
        if current_fold_ids is None:
            current_fold_ids = [metadata.get("fold_id")]
        if not isinstance(current_fold_ids, list) or not all(
            isinstance(item, str) and item for item in current_fold_ids
        ):
            raise ValueError("Context-retrieval export is missing valid fold ID metadata")
        sample_fold_mismatches = {
            sample.query_id: sample.fold_id
            for sample in samples.values()
            if sample.fold_id not in current_fold_ids
        }
        if sample_fold_mismatches:
            raise ValueError(
                "Context-retrieval sample fold IDs disagree with metadata: "
                f"{sample_fold_mismatches}"
            )
        duplicate_folds = set(fold_ids) & set(current_fold_ids)
        if duplicate_folds:
            raise ValueError(
                "Duplicate context-retrieval fold export: "
                + ", ".join(sorted(duplicate_folds))
            )
        fold_ids.extend(current_fold_ids)
        duplicate_ids = set(merged) & set(samples)
        if duplicate_ids:
            raise ValueError(
                "Context-retrieval fold exports overlap on query IDs: "
                + ", ".join(sorted(duplicate_ids))
            )
        merged.update(samples)
        run_metadata.append(metadata)

    assert first_metadata is not None
    if expected_test_query_ids is not None and set(merged) != expected_test_query_ids:
        missing_ids = expected_test_query_ids - set(merged)
        extra_ids = set(merged) - expected_test_query_ids
        raise ValueError(
            "Context-retrieval exports do not cover the complete held-out test set; "
            f"missing={sorted(missing_ids)}, extra={sorted(extra_ids)}"
        )
    merged_metadata = {
        **first_metadata,
        "fold_ids": sorted(fold_ids),
        "retrieval_run_count": len(run_metadata),
        "retrieval_runs": run_metadata,
    }
    return merged_metadata, merged


def validate_test_reference_context_coverage(
    *,
    references: Mapping[str, ReferenceAnswerRecord],
    contexts: Mapping[str, ContextRetrievalSample],
    expected_test_query_ids: Sequence[str],
) -> None:
    """Require all test retrievals and every answerable test reference to align."""

    expected = set(expected_test_query_ids)
    extra_reference_ids = set(references) - expected
    if extra_reference_ids:
        raise ValueError(
            "Approved reference answers contain IDs outside the test query manifest: "
            + ", ".join(sorted(extra_reference_ids))
        )
    missing_context_ids = expected - set(contexts)
    extra_context_ids = set(contexts) - expected
    if missing_context_ids or extra_context_ids:
        raise ValueError(
            "Retrieved contexts do not exactly cover the test query manifest; "
            f"missing={sorted(missing_context_ids)}, extra={sorted(extra_context_ids)}"
        )


async def _score_one(
    *,
    query_id: str,
    user_input: str,
    reference: str,
    retrieved_contexts: Sequence[str],
    metric: ContextMetric,
) -> ContextMetricScore:
    if not retrieved_contexts:
        return ContextMetricScore(query_id=query_id, status="no_retrieved_context")
    try:
        result = await metric.ascore(
            user_input=user_input,
            reference=reference,
            retrieved_contexts=list(retrieved_contexts),
        )
    except Exception as exc:  # noqa: BLE001 - preserve provider errors, not fake zeros
        return ContextMetricScore(
            query_id=query_id,
            status="error",
            error_type=type(exc).__name__,
        )
    try:
        score = float(getattr(result, "value", None))
    except (TypeError, ValueError):
        return ContextMetricScore(
            query_id=query_id,
            status="invalid_score",
            error_type="NonNumericMetricValue",
        )
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        return ContextMetricScore(
            query_id=query_id,
            status="invalid_score",
            error_type="OutOfRangeMetricValue",
        )
    return ContextMetricScore(query_id=query_id, status="scored", score=score)


async def score_context_metric(
    *,
    references: dict[str, ReferenceAnswerRecord],
    contexts: dict[str, ContextRetrievalSample],
    metric: ContextMetric,
) -> list[ContextMetricScore]:
    """Score approved reference/retrieval intersections sequentially."""

    results: list[ContextMetricScore] = []
    for query_id, reference in references.items():
        context_sample = contexts.get(query_id)
        if context_sample is None:
            continue
        if context_sample.user_input != reference.user_input:
            raise ValueError(f"Question text mismatch between reference and retrieval for {query_id}")
        results.append(
            await _score_one(
                query_id=query_id,
                user_input=reference.user_input,
                reference=reference.reference_answer or "",
                retrieved_contexts=[item.text for item in context_sample.retrieved_contexts],
                metric=metric,
            )
        )
    return results