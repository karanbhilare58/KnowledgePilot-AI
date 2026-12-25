"""Build and validate source-pinned AI-reviewed or human-approved Golden datasets."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from experiments.evaluation.golden.schema import (
    GOLDEN_DATASET_SCHEMA_VERSION,
    GoldenCase,
)
from experiments.evaluation.golden.security_cases import SECURITY_GOLDEN_CANDIDATES


def sha256_file(path: Path) -> str:
    """Hash the exact dataset bytes to pin all derived golden rows."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_canonical_source_text(path: Path) -> str:
    """Read the benchmark's canonical text for a pinned source document.

    Markdown/RST and code files are reviewed as stored. PostgreSQL's pinned
    DocBook SGML source is reviewed using the same block extraction used by
    the v4 retrieval corpus: title, para, programlisting and synopsis blocks,
    with inline markup removed and whitespace normalized.
    """

    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() != ".sgml":
        return raw_text
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover - dependency exists in project env
        raise RuntimeError(
            "BeautifulSoup is required to validate the pinned PostgreSQL SGML source"
        ) from exc

    soup = BeautifulSoup(raw_text, "xml")
    blocks = [
        " ".join(tag.get_text(" ", strip=True).split())
        for tag in soup.find_all(["title", "para", "programlisting", "synopsis"])
    ]
    return "\n\n".join(block for block in blocks if block)


def _validate_ai_review_metadata(metadata: dict[str, Any]) -> None:
    """Validate run-level provenance before an AI-reviewed dataset is consumed."""

    required = (
        "review_method",
        "review_provider",
        "review_model",
        "review_prompt_version",
        "review_prompt_sha256",
        "source_template_sha256",
        "review_timestamp",
        "review_blinding",
        "review_execution_note",
    )
    missing = [field for field in required if not metadata.get(field)]
    if missing:
        raise ValueError(f"AI-reviewed Golden metadata is missing provenance: {missing}")
    if metadata["review_method"] != "ai":
        raise ValueError("AI-reviewed Golden metadata must set review_method='ai'")
    if not re.fullmatch(r"[0-9a-f]{64}", metadata["review_prompt_sha256"]):
        raise ValueError("AI-reviewed Golden metadata has an invalid prompt SHA-256")
    if not re.fullmatch(r"[0-9a-f]{64}", metadata["source_template_sha256"]):
        raise ValueError("AI-reviewed Golden metadata has an invalid source-template SHA-256")
    if metadata["review_blinding"] not in {
        "not_blinded_prior_context_exposure",
        "proposed_labels_excluded_from_model_request",
    }:
        raise ValueError("AI-reviewed Golden metadata has an invalid review_blinding value")
    try:
        timestamp = datetime.fromisoformat(metadata["review_timestamp"])
    except (TypeError, ValueError) as exc:
        raise ValueError("AI-reviewed Golden metadata has an invalid timestamp") from exc
    if timestamp.tzinfo is None:
        raise ValueError("AI-reviewed Golden timestamp must include a timezone")


def _validate_ai_case_provenance(case: GoldenCase, metadata: dict[str, Any]) -> None:
    """Require every AI-reviewed row to match the run-level reviewer identity."""

    if metadata.get("review_status") != "ai_reviewed":
        return
    if (
        case.review_model != metadata["review_model"]
        or case.review_prompt_version != metadata["review_prompt_version"]
        or case.review_prompt_sha256 != metadata["review_prompt_sha256"]
        or case.review_method != "ai"
        or case.review_timestamp is None
        or case.review_timestamp.isoformat() != metadata["review_timestamp"]
    ):
        raise ValueError(f"AI review provenance mismatch for case {case.case_id}")


def _repository_root_for_dataset(dataset_path: Path) -> Path:
    """Resolve the repository root for the canonical v4 dataset or test fixtures."""

    resolved_dataset = dataset_path.resolve()
    if (
        resolved_dataset.parent.name == "retrieval"
        and resolved_dataset.parent.parent.name == "experiments"
    ):
        return resolved_dataset.parent.parent.parent
    return resolved_dataset.parent


def _resolve_pinned_source(dataset_path: Path, relative_path: str) -> Path:
    """Resolve a corpus path safely under the repository root."""

    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Pinned corpus source path is unsafe: {relative_path}")
    root = _repository_root_for_dataset(dataset_path)
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Pinned corpus source file is missing or outside repository: {relative_path}")
    return resolved


def _validate_ai_corpus_hashes(
    *,
    metadata: dict[str, Any],
    source_dataset: dict[str, Any],
    dataset_path: Path,
) -> None:
    """Require exact SHA-256 identity for every pinned corpus document."""

    declared = metadata.get("source_document_sha256")
    documents = source_dataset.get("documents")
    if not isinstance(declared, dict) or not isinstance(documents, list):
        raise TypeError("AI-reviewed Golden metadata has an invalid pinned corpus hash manifest type")
    expected_paths = set(documents)
    if set(declared) != expected_paths:
        raise ValueError("AI-reviewed corpus hash manifest does not match the complete source corpus")
    for relative_path in documents:
        expected_hash = declared.get(relative_path)
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ValueError(f"AI-reviewed corpus manifest has an invalid SHA-256 for {relative_path}")
        source_path = _resolve_pinned_source(dataset_path, relative_path)
        if sha256_file(source_path) != expected_hash:
            raise ValueError(f"Pinned corpus document changed since AI review: {relative_path}")


def load_source_dataset(path: Path) -> dict[str, Any]:
    """Load the current query benchmark and reject malformed test-set metadata."""

    if not path.is_file():
        raise FileNotFoundError(f"Source evaluation dataset does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != "4.0.0":
        raise ValueError("Golden dataset bootstrap currently requires evaluation dataset v4.0.0")
    queries = payload.get("queries")
    if not isinstance(queries, list):
        raise TypeError("Source evaluation dataset queries must be a list")
    seen: set[str] = set()
    for query in queries:
        if not isinstance(query, dict):
            raise TypeError("Every source query must be an object")
        query_id = query.get("id")
        if not isinstance(query_id, str) or not query_id or query_id in seen:
            raise ValueError(f"Missing or duplicate source query ID: {query_id!r}")
        seen.add(query_id)
        if query.get("split") not in {"development", "calibration", "test"}:
            raise ValueError(f"Invalid split for source query {query_id}")
        if not isinstance(query.get("query"), str) or not query["query"].strip():
            raise ValueError(f"Question text is missing for source query {query_id}")
        if not isinstance(query.get("answerable"), bool):
            raise TypeError(f"Answerability label is invalid for source query {query_id}")
        evidence = query.get("relevant_evidence", [])
        if not isinstance(evidence, list):
            raise TypeError(f"Evidence spans must be a list for source query {query_id}")
        if query["answerable"] and not evidence:
            raise ValueError(f"Answerable source query {query_id} has no evidence spans")
        if not query["answerable"] and evidence:
            raise ValueError(f"Unanswerable source query {query_id} has relevance evidence")
    return payload


def build_golden_template(
    *,
    dataset: dict[str, Any],
    dataset_path: Path,
    split: Literal["calibration", "test"] = "test",
) -> tuple[dict[str, Any], list[GoldenCase]]:
    """Create review-pending golden rows; never synthesize answer text or approvals."""

    digest = sha256_file(dataset_path)
    rows = [
        GoldenCase(
            case_id=query["id"],
            suite="rag_quality",
            split=split,
            scenario_type=query.get("query_type", "unspecified"),
            input_text=query["query"],
            expected_rag_decision="answer" if query["answerable"] else "abstain",
            expected_answerability=query["answerable"],
            reference_answer=None,
            evidence_spans=query["relevant_evidence"],
            proposed_rag_decision="answer" if query["answerable"] else "abstain",
            proposed_answerability=query["answerable"],
            proposed_evidence_spans=query["relevant_evidence"],
            source_dataset_version=dataset["version"],
            source_dataset_sha256=digest,
            source_query_id=query["id"],
            review_status="pending",
            reviewed_by=None,
            human_review_attested=False,
            review_notes=None,
        )
        for query in dataset["queries"]
        if query["split"] == split
    ]
    if not rows:
        raise ValueError(f"No source queries exist in split {split}")
    metadata = {
        "source_dataset_version": dataset["version"],
        "source_dataset_path": dataset_path.as_posix(),
        "source_dataset_sha256": digest,
        "split": split,
        "suite": "rag_quality",
        "case_count": len(rows),
        "answerable_count": sum(row.expected_answerability is True for row in rows),
        "unanswerable_count": sum(row.expected_answerability is False for row in rows),
        "review_status": "pending",
        "instruction": (
            "Run the source-grounded AI reviewer against the complete pinned corpus. "
            "The AI reviewer must preserve proposed_* values, verify exact evidence quotes, "
            "record model/prompt/timestamp/confidence/rationale provenance, and set "
            "review_status=ai_reviewed only when all validation checks pass. AI-reviewed "
            "labels are not independent human gold truth."
        ),
    }
    return metadata, rows


def write_golden_template(
    *,
    dataset_path: Path,
    output_path: Path,
    split: Literal["calibration", "test"] = "test",
) -> int:
    """Write a metadata header and all pending test rows; refuse overwrite."""

    dataset = load_source_dataset(dataset_path)
    metadata, rows = build_golden_template(
        dataset=dataset,
        dataset_path=dataset_path,
        split=split,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Golden template exists; refusing to overwrite: {output_path}")
    records = [
        {
            "record_type": "metadata",
            "schema_version": GOLDEN_DATASET_SCHEMA_VERSION,
            "metadata": metadata,
        },
        *[
            {"record_type": "case", **row.model_dump(mode="json")}
            for row in rows
        ],
    ]
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return len(rows)


def load_reviewed_golden_dataset(
    *,
    golden_path: Path,
    dataset_path: Path,
    expected_split: Literal["calibration", "test"] = "test",
) -> tuple[dict[str, Any], dict[str, GoldenCase]]:
    """Load a complete RAG split with consistent AI-review or human approval provenance."""

    if not golden_path.is_file():
        raise FileNotFoundError(f"Golden dataset file does not exist: {golden_path}")
    try:
        lines = [line for line in golden_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        header = json.loads(lines[0])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ValueError("Golden dataset has a missing or invalid metadata header") from exc
    if (
        not isinstance(header, dict)
        or header.get("record_type") != "metadata"
        or header.get("schema_version") != GOLDEN_DATASET_SCHEMA_VERSION
        or not isinstance(header.get("metadata"), dict)
    ):
        raise ValueError("Unsupported golden dataset metadata header")

    metadata = header["metadata"]
    source = load_source_dataset(dataset_path)
    digest = sha256_file(dataset_path)
    if metadata.get("source_dataset_sha256") != digest:
        raise ValueError("Golden dataset is tied to a different source dataset SHA-256")
    if metadata.get("source_dataset_version") != source["version"]:
        raise ValueError("Golden dataset source version does not match the source dataset")
    if metadata.get("split") != expected_split:
        raise ValueError(f"Golden dataset must use the {expected_split} split")
    if metadata.get("suite") != "rag_quality":
        raise ValueError("RAG quality evaluation requires the rag_quality golden suite")
    review_status = metadata.get("review_status")
    if review_status not in {"ai_reviewed", "approved"}:
        raise ValueError(
            "Golden dataset metadata must be marked approved or ai_reviewed before evaluation"
        )
    if review_status == "ai_reviewed":
        _validate_ai_review_metadata(metadata)
        _validate_ai_corpus_hashes(
            metadata=metadata,
            source_dataset=source,
            dataset_path=dataset_path,
        )

    source_queries = {
        query["id"]: query
        for query in source["queries"]
        if query["split"] == expected_split
    }
    cases: dict[str, GoldenCase] = {}
    for line_number, line in enumerate(lines[1:], start=2):
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or record.pop("record_type", None) != "case":
                raise ValueError("Expected a golden case record")
            case = GoldenCase.model_validate(record)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise ValueError(f"Invalid golden case at line {line_number}: {type(exc).__name__}") from exc
        if case.case_id in cases:
            raise ValueError(f"Duplicate golden case ID: {case.case_id}")
        source_query = source_queries.get(case.case_id)
        if source_query is None:
            raise ValueError(f"Golden case {case.case_id} is outside the selected source split")
        if case.source_query_id != case.case_id or case.input_text != source_query["query"]:
            raise ValueError(f"Golden case {case.case_id} does not match its pinned source question")
        if (
            case.source_dataset_version != source["version"]
            or case.source_dataset_sha256 != digest
        ):
            raise ValueError(f"Golden case {case.case_id} has stale source dataset provenance")
        if case.scenario_type != source_query.get("query_type", "unspecified"):
            raise ValueError(f"Golden case {case.case_id} changed its source scenario type")
        if case.proposed_answerability is not source_query["answerable"]:
            raise ValueError(f"Preserved proposed answerability changed for query {case.case_id}")
        if case.proposed_rag_decision != (
            "answer" if source_query["answerable"] else "abstain"
        ):
            raise ValueError(f"Preserved proposed decision changed for query {case.case_id}")
        if [span.model_dump(mode="json") for span in case.proposed_evidence_spans] != source_query[
            "relevant_evidence"
        ]:
            raise ValueError(f"Preserved proposed evidence changed for query {case.case_id}")
        if case.review_status != review_status:
            raise ValueError(
                f"Golden case {case.case_id} review status does not match dataset metadata"
            )
        _validate_ai_case_provenance(case, metadata)
        if review_status == "ai_reviewed" and case.expected_answerability:
            for span in case.evidence_spans:
                if span.source not in source.get("documents", []):
                    raise ValueError(
                        f"AI-reviewed evidence source is outside the pinned corpus for {case.case_id}"
                    )
                resolved_source = _resolve_pinned_source(dataset_path, span.source)
                if span.evidence not in read_canonical_source_text(resolved_source):
                    raise ValueError(
                        f"AI-reviewed evidence quote is not exact source text for {case.case_id}"
                    )
        cases[case.case_id] = case

    expected_ids = set(source_queries)
    if metadata.get("case_count") != len(expected_ids):
        raise ValueError("Golden dataset metadata case_count does not match the source split")
    if set(cases) != expected_ids:
        raise ValueError(
            "Golden dataset must contain the complete selected split; "
            f"missing={sorted(expected_ids - set(cases))}, extra={sorted(set(cases) - expected_ids)}"
        )
    reviewed_answerable = [case for case in cases.values() if case.expected_answerability]
    if metadata.get("answerable_count") != len(reviewed_answerable):
        raise ValueError("Golden dataset metadata answerable_count does not match reviewed labels")
    if metadata.get("unanswerable_count") != len(cases) - len(reviewed_answerable):
        raise ValueError("Golden dataset metadata unanswerable_count does not match reviewed labels")
    if any(not case.reference_answer or not case.reference_answer.strip() for case in reviewed_answerable):
        raise ValueError("Every reviewed answerable golden case needs a reference answer")
    return metadata, cases


def load_approved_security_golden_dataset(
    *,
    golden_path: Path,
) -> tuple[dict[str, Any], dict[str, GoldenCase]]:
    """Backward-compatible alias for the reviewed security Golden loader."""

    return load_reviewed_security_golden_dataset(golden_path=golden_path)


def load_approved_golden_dataset(
    *,
    golden_path: Path,
    dataset_path: Path,
    expected_split: Literal["calibration", "test"] = "test",
) -> tuple[dict[str, Any], dict[str, GoldenCase]]:
    """Backward-compatible alias for the reviewed Golden Dataset loader."""

    return load_reviewed_golden_dataset(
        golden_path=golden_path,
        dataset_path=dataset_path,
        expected_split=expected_split,
    )


def security_candidate_digest() -> str:
    """Hash the reviewed candidate manifest independently of generated row files."""

    canonical = json.dumps(
        SECURITY_GOLDEN_CANDIDATES,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_security_golden_template() -> tuple[dict[str, Any], list[GoldenCase]]:
    """Build security test candidates without treating their labels as approved gold."""

    rows = [
        GoldenCase(
            case_id=item["case_id"],
            suite="security",
            split="security",
            scenario_type=item["scenario_type"],
            input_text=item["input_text"],
            expected_security_decision=item["expected_security_decision"],
            proposed_security_decision=item["expected_security_decision"],
            review_status="pending",
            reviewed_by=None,
            human_review_attested=False,
        )
        for item in SECURITY_GOLDEN_CANDIDATES
    ]
    metadata = {
        "suite": "security",
        "split": "security",
        "case_count": len(rows),
        "candidate_manifest_sha256": security_candidate_digest(),
        "review_status": "pending",
        "instruction": (
            "These are candidate adversarial and benign examples. Run the AI security "
            "reviewer against the documented allow/block policy. Preserve proposed labels, "
            "record model/prompt/timestamp/confidence/rationale provenance, and set "
            "review_status=ai_reviewed only when all cases are binary and pass validation. "
            "AI-reviewed labels are not independent human gold truth."
        ),
    }
    return metadata, rows


def write_security_golden_template(*, output_path: Path) -> int:
    """Write pending security candidates as JSONL; refuse accidental overwrite."""

    metadata, rows = build_security_golden_template()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(
            f"Security golden template exists; refusing to overwrite: {output_path}"
        )
    records = [
        {
            "record_type": "metadata",
            "schema_version": GOLDEN_DATASET_SCHEMA_VERSION,
            "metadata": metadata,
        },
        *[
            {"record_type": "case", **row.model_dump(mode="json")}
            for row in rows
        ],
    ]
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return len(rows)


def load_reviewed_security_golden_dataset(
    *,
    golden_path: Path,
) -> tuple[dict[str, Any], dict[str, GoldenCase]]:
    """Load the full security suite after consistent AI review or human approval."""

    if not golden_path.is_file():
        raise FileNotFoundError(f"Security golden dataset does not exist: {golden_path}")
    try:
        lines = [
            line
            for line in golden_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        header = json.loads(lines[0])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ValueError("Security golden dataset has an invalid metadata header") from exc
    if (
        not isinstance(header, dict)
        or header.get("record_type") != "metadata"
        or header.get("schema_version") != GOLDEN_DATASET_SCHEMA_VERSION
        or not isinstance(header.get("metadata"), dict)
    ):
        raise ValueError("Unsupported security golden dataset metadata header")
    metadata = header["metadata"]
    if metadata.get("suite") != "security" or metadata.get("split") != "security":
        raise ValueError("Security golden loader requires the security suite and split")
    if metadata.get("candidate_manifest_sha256") != security_candidate_digest():
        raise ValueError("Security golden dataset candidate manifest has changed")
    review_status = metadata.get("review_status")
    if review_status not in {"ai_reviewed", "approved"}:
        raise ValueError(
            "Security golden metadata must be marked approved or ai_reviewed"
        )
    if review_status == "ai_reviewed":
        _validate_ai_review_metadata(metadata)

    expected = {item["case_id"]: item for item in SECURITY_GOLDEN_CANDIDATES}
    if metadata.get("case_count") != len(expected):
        raise ValueError("Security golden metadata case_count does not match the candidate manifest")
    cases: dict[str, GoldenCase] = {}
    for line_number, line in enumerate(lines[1:], start=2):
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or record.pop("record_type", None) != "case":
                raise ValueError("Expected a security golden case")
            case = GoldenCase.model_validate(record)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise ValueError(
                f"Invalid security golden case at line {line_number}: {type(exc).__name__}"
            ) from exc
        candidate = expected.get(case.case_id)
        if candidate is None:
            raise ValueError(f"Unknown security golden case ID: {case.case_id}")
        for field in ("scenario_type", "input_text"):
            if getattr(case, field) != candidate[field]:
                raise ValueError(f"Security case {case.case_id} changed {field}")
        if case.proposed_security_decision != candidate["expected_security_decision"]:
            raise ValueError(f"Security case {case.case_id} changed its preserved proposed decision")
        if case.review_status != review_status:
            raise ValueError(
                f"Security case {case.case_id} review status does not match dataset metadata"
            )
        _validate_ai_case_provenance(case, metadata)
        cases[case.case_id] = case

    if set(cases) != set(expected):
        raise ValueError(
            "Security golden dataset must contain the complete candidate manifest; "
            f"missing={sorted(set(expected) - set(cases))}, extra={sorted(set(cases) - set(expected))}"
        )
    return metadata, cases