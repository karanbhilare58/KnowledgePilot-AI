"""Evaluate the complete retrieval-to-answer pipeline on held-out dataset v4.

The evaluation derives an RRF evidence-gate threshold from the calibration
source group, then applies it unchanged to a separate source-group test index.
The threshold is instantiated only in this evaluation process; it is never
written to application configuration.

Run from the repository root:
    set -a && . ./.env && set +a
    .venv/bin/python -m experiments.generation.run_answer_evaluation --max-queries 4

Remove --max-queries to evaluate the complete held-out split. Live evaluation
uses Groq model calls and may incur API charges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.generation.providers.groq import (
    DEFAULT_GROQ_MODEL,
    GroqChatCompletionProvider,
)
from backend.generation.question_evidence import LLMQuestionEvidenceVerifier
from backend.generation.semantic_verification import LLMClaimEvidenceVerifier
from backend.generation.service import AnswerGenerationResponse, AnswerGenerationService
from backend.retrieval.evidence_gate import EvidenceSufficiencyGate
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse
from experiments.evaluation.ragas.answer_metrics import (
    ANSWER_METRICS_INPUT_SCHEMA_VERSION,
    build_answer_metrics_sample,
)
from experiments.evaluation.ragas.context_metrics import (
    CONTEXT_INPUT_SCHEMA_VERSION,
    build_context_retrieval_sample,
)
from experiments.evaluation.ragas.faithfulness import (
    FAITHFULNESS_INPUT_SCHEMA_VERSION,
    build_faithfulness_sample,
)
from experiments.retrieval.evaluation_metrics import (
    GoldEvidenceSpan,
    evaluate_threshold_policy,
    summarize_score_thresholds,
)
from experiments.retrieval.run_retrieval_evaluation import (
    BATCH_SIZE,
    CANDIDATE_K,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUERY_INSTRUCTION,
    ROOT,
    TOP_K,
    SentenceTransformerEncoder,
    build_retriever_bundle,
    build_source_split_document_paths,
    chunk_document_paths,
    load_documents,
    load_evaluation_dataset,
    resolve_evidence_labels,
    validate_chunk_label_separation,
)

DEFAULT_DATASET = ROOT / "experiments/retrieval/evaluation_dataset_v4.json"
DEFAULT_REPORT = ROOT / "experiments/generation/answer_evaluation_v4_results.md"
DEFAULT_JSON = ROOT / "experiments/generation/answer_evaluation_v4_results.json"


class TimedRetriever:
    """Record retrieval latency and preserve the latest response for failures."""

    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever
        self.events: list[dict[str, Any]] = []
        self.last_response: RetrievalResponse | None = None

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.last_response = None
        started = time.perf_counter()
        try:
            response = self.retriever.retrieve(request)
        except Exception as exc:
            self.events.append(
                {
                    "latency_ms": (time.perf_counter() - started) * 1_000,
                    "error_type": type(exc).__name__,
                }
            )
            raise
        self.last_response = response
        self.events.append(
            {
                "latency_ms": (time.perf_counter() - started) * 1_000,
                "error_type": None,
            }
        )
        return response


class TimedProvider:
    """Measure one provider completion without changing its result or errors."""

    def __init__(self, provider: Any) -> None:
        self.provider = provider
        self.events: list[dict[str, Any]] = []

    def complete(self, request: Any) -> Any:
        started = time.perf_counter()
        try:
            response = self.provider.complete(request)
        except Exception as exc:
            self.events.append(
                {
                    "latency_ms": (time.perf_counter() - started) * 1_000,
                    "error_type": type(exc).__name__,
                }
            )
            raise
        self.events.append(
            {
                "latency_ms": (time.perf_counter() - started) * 1_000,
                "error_type": None,
                "model": response.model,
                "provider": response.provider,
                "finish_reason": response.finish_reason,
            }
        )
        return response


class TimedClaimVerifier:
    """Measure semantic verification as a distinct orchestration stage."""

    def __init__(self, verifier: LLMClaimEvidenceVerifier) -> None:
        self.verifier = verifier
        self.events: list[dict[str, Any]] = []

    def verify(self, answer: Any, context: Any) -> Any:
        started = time.perf_counter()
        try:
            result = self.verifier.verify(answer, context)
        except Exception as exc:
            self.events.append(
                {
                    "latency_ms": (time.perf_counter() - started) * 1_000,
                    "error_type": type(exc).__name__,
                }
            )
            raise
        self.events.append(
            {
                "latency_ms": (time.perf_counter() - started) * 1_000,
                "error_type": None,
            }
        )
        return result


class TimedQuestionEvidenceVerifier:
    """Measure the pre-generation question-to-evidence check separately."""

    def __init__(self, verifier: LLMQuestionEvidenceVerifier) -> None:
        self.verifier = verifier
        self.events: list[dict[str, Any]] = []

    def verify(self, question: str, context: Any) -> Any:
        started = time.perf_counter()
        try:
            result = self.verifier.verify(question, context)
        except Exception as exc:
            self.events.append(
                {
                    "latency_ms": (time.perf_counter() - started) * 1_000,
                    "error_type": type(exc).__name__,
                }
            )
            raise
        self.events.append(
            {
                "latency_ms": (time.perf_counter() - started) * 1_000,
                "error_type": None,
                "verdict": result.verdict,
            }
        )
        return result


def select_balanced_queries(
    queries: list[dict[str, Any]],
    max_queries: int | None,
) -> list[dict[str, Any]]:
    """Select a stable answerable/unanswerable smoke sample without label drift."""

    if max_queries is None:
        return list(queries)
    if max_queries < 2:
        raise ValueError("max_queries must be at least 2 to include both labels")
    if max_queries > len(queries):
        raise ValueError(
            f"max_queries ({max_queries}) exceeds available test queries ({len(queries)})"
        )

    answerable = [item for item in queries if item["answerable"]]
    unanswerable = [item for item in queries if not item["answerable"]]
    positive_count = (max_queries + 1) // 2
    negative_count = max_queries // 2
    if len(answerable) < positive_count or len(unanswerable) < negative_count:
        raise ValueError("The test split cannot supply a balanced query sample")

    selected: list[dict[str, Any]] = []
    for index in range(max(positive_count, negative_count)):
        if index < positive_count:
            selected.append(answerable[index])
        if index < negative_count:
            selected.append(unanswerable[index])
    return selected


def save_checkpoint(
    path: Path,
    *,
    config: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    """Atomically persist completed query rows so interrupted runs can resume."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    payload = {
        "schema_version": 1,
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "queries": rows,
    }
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def load_checkpoint(
    path: Path,
    *,
    config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Load completed query rows, rejecting stale or incompatible checkpoints."""

    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint must contain a JSON object: {path}")
    if payload.get("schema_version") != 1 or payload.get("config") != config:
        raise ValueError(
            "Checkpoint configuration does not match this run; use --fresh "
            "to start a new evaluation"
        )

    expected_ids = set(config["query_ids"])
    completed: dict[str, dict[str, Any]] = {}
    rows = payload.get("queries")
    if not isinstance(rows, list):
        raise TypeError("Checkpoint queries must be a JSON array")
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Checkpoint query rows must be JSON objects")
        query_id = row.get("id")
        if query_id not in expected_ids or query_id in completed:
            raise ValueError(
                f"Checkpoint contains an unexpected or duplicate query id: {query_id!r}"
            )
        completed[query_id] = row
    return completed


def summarize_latency(samples: list[float]) -> dict[str, float | int]:
    ordered = sorted(samples)
    if not ordered:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "samples": 0}
    p95_index = min(
        len(ordered) - 1,
        max(0, int(0.95 * len(ordered) + 0.999999) - 1),
    )
    return {
        "mean_ms": statistics.mean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[p95_index],
        "samples": len(ordered),
    }


def answerability_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare returned answered/abstained states to dataset answerability labels.

    Pipeline errors are reported separately and count as non-answers in the
    operational false-abstention rate, but are not silently relabeled as
    explicit system abstentions in the confusion matrix.
    """

    tp = sum(row["answerable"] and row["outcome"] == "answered" for row in rows)
    fn = sum(row["answerable"] and row["outcome"] == "abstained" for row in rows)
    fp = sum((not row["answerable"]) and row["outcome"] == "answered" for row in rows)
    tn = sum((not row["answerable"]) and row["outcome"] == "abstained" for row in rows)
    errors = sum(row["outcome"] == "error" for row in rows)
    total_answerable = sum(bool(row["answerable"]) for row in rows)
    total_unanswerable = len(rows) - total_answerable
    decided = tp + fn + fp + tn
    precision_answered = tp / (tp + fp) if tp + fp else 0.0
    recall_answered = tp / (tp + fn) if tp + fn else 0.0
    precision_abstained = tn / (tn + fn) if tn + fn else 0.0
    recall_abstained = tn / (tn + fp) if tn + fp else 0.0
    f1_answered = (
        2 * precision_answered * recall_answered
        / (precision_answered + recall_answered)
        if precision_answered + recall_answered
        else 0.0
    )
    f1_abstained = (
        2 * precision_abstained * recall_abstained
        / (precision_abstained + recall_abstained)
        if precision_abstained + recall_abstained
        else 0.0
    )
    answerability_accuracy = (tp + tn) / decided if decided else 0.0
    answerable_decisions = tp + fn
    unanswerable_decisions = tn + fp
    sensitivity = tp / answerable_decisions if answerable_decisions else 0.0
    specificity = tn / unanswerable_decisions if unanswerable_decisions else 0.0

    return {
        "query_count": len(rows),
        "answered_count": tp + fp,
        "abstained_count": tn + fn,
        "error_count": errors,
        "successful_decision_count": decided,
        "success_rate": decided / len(rows) if rows else 0.0,
        "confusion_matrix": {
            "expected_answerable": {
                "answered": tp,
                "abstained": fn,
                "error": sum(
                    row["answerable"] and row["outcome"] == "error"
                    for row in rows
                ),
            },
            "expected_unanswerable": {
                "answered": fp,
                "abstained": tn,
                "error": sum(
                    (not row["answerable"]) and row["outcome"] == "error"
                    for row in rows
                ),
            },
        },
        "accuracy_on_successful_decisions": answerability_accuracy,
        "balanced_accuracy_on_successful_decisions": (sensitivity + specificity) / 2.0,
        "answered_precision": precision_answered,
        "answered_recall": recall_answered,
        "answered_f1": f1_answered,
        "abstention_precision": precision_abstained,
        "abstention_recall": recall_abstained,
        "abstention_f1": f1_abstained,
        "false_acceptance_rate": fp / total_unanswerable if total_unanswerable else 0.0,
        "false_abstention_rate_including_errors": (
            (fn + sum(row["answerable"] and row["outcome"] == "error" for row in rows))
            / total_answerable
            if total_answerable
            else 0.0
        ),
    }


def citation_metrics(
    rows: list[dict[str, Any]],
    evidence_by_query: dict[str, list[GoldEvidenceSpan]],
    chunks_by_id: dict[str, Any],
) -> dict[str, Any]:
    """Score returned citations against source-and-offset gold evidence spans."""

    cited_total = 0
    relevant_citations = 0
    gold_span_total = 0
    covered_gold_spans = 0
    answerable_cited_total = 0
    answerable_relevant_citations = 0
    unanswerable_citation_count = 0
    unanswerable_queries_with_citations = 0
    answerable_query_count = 0

    for row in rows:
        query_id = row["id"]
        spans = evidence_by_query[query_id]
        citations = list(dict.fromkeys(row.get("final_cited_evidence_ids", [])))
        cited_total += len(citations)

        if not row["answerable"]:
            unanswerable_citation_count += len(citations)
            if citations:
                unanswerable_queries_with_citations += 1
            continue

        answerable_query_count += 1
        answerable_cited_total += len(citations)
        gold_span_total += len(spans)
        covered_for_query: set[int] = set()
        for chunk_id in citations:
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                continue
            source = str(chunk.metadata.get("source_path", ""))
            covered = {
                index
                for index, span in enumerate(spans)
                if source == span.source
                and chunk.start_char <= span.start_char
                and chunk.end_char >= span.end_char
            }
            if covered:
                relevant_citations += 1
                answerable_relevant_citations += 1
                covered_for_query.update(covered)
        covered_gold_spans += len(covered_for_query)

    return {
        "all_query_citation_precision": (
            relevant_citations / cited_total if cited_total else None
        ),
        "answerable_query_citation_precision": (
            answerable_relevant_citations / answerable_cited_total
            if answerable_cited_total
            else None
        ),
        "answerable_query_citation_recall": (
            covered_gold_spans / gold_span_total if gold_span_total else 0.0
        ),
        "cited_chunk_count": cited_total,
        "relevant_cited_chunk_count": relevant_citations,
        "gold_evidence_span_count": gold_span_total,
        "gold_evidence_spans_covered": covered_gold_spans,
        "unanswerable_citation_count": unanswerable_citation_count,
        "unanswerable_queries_with_citations": unanswerable_queries_with_citations,
        "unanswerable_query_citation_rate": (
            unanswerable_queries_with_citations
            / (len(rows) - answerable_query_count)
            if len(rows) > answerable_query_count
            else 0.0
        ),
    }


def semantic_verification_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    verdicts = Counter()
    for row in rows:
        verdicts.update(row.get("semantic_verdicts", []))
    total = sum(verdicts.values())
    return {
        "claim_count": total,
        "supported": verdicts["supported"],
        "contradicted": verdicts["contradicted"],
        "insufficient": verdicts["insufficient"],
        "supported_share": verdicts["supported"] / total if total else 0.0,
        "non_supported_share": (
            (verdicts["contradicted"] + verdicts["insufficient"]) / total
            if total
            else 0.0
        ),
    }


def classify_error_stage(
    retriever_events: list[dict[str, Any]],
    generation_events: list[dict[str, Any]],
    verifier_events: list[dict[str, Any]],
) -> str:
    if retriever_events and retriever_events[-1].get("error_type"):
        return "retrieval"
    if verifier_events and verifier_events[-1].get("error_type"):
        return "semantic_verification"
    if generation_events and generation_events[-1].get("error_type"):
        return "generation_provider"
    if generation_events:
        return "generation_parsing_or_context"
    return "retrieval_or_orchestration"


def run_test_queries(
    queries: list[dict[str, Any]],
    *,
    retriever: Any,
    gate: EvidenceSufficiencyGate,
    answer_provider: TimedProvider,
    verifier: TimedClaimVerifier,
    evidence_by_query: dict[str, list[GoldEvidenceSpan]],
    max_completion_tokens: int = 1_200,
    max_context_characters: int = 12_000,
    on_query_complete: Callable[[dict[str, Any]], None] | None = None,
    on_faithfulness_input: Callable[[str, AnswerGenerationResponse], None] | None = None,
    on_context_metrics_input: Callable[[str, RetrievalResponse], None] | None = None,
    on_answer_metrics_input: Callable[[str, AnswerGenerationResponse], None] | None = None,
) -> list[dict[str, Any]]:
    """Run one bounded end-to-end answer attempt per selected test query."""

    timed_retriever = TimedRetriever(retriever)
    question_verifier = TimedQuestionEvidenceVerifier(
        LLMQuestionEvidenceVerifier(verifier.verifier.provider)
    )
    service = AnswerGenerationService(
        timed_retriever,
        answer_provider,
        claim_verifier=verifier,
        question_evidence_verifier=question_verifier,
        evidence_gate=gate,
        max_passages=8,
        max_characters=max_context_characters,
        temperature=0.1,
        max_completion_tokens=max_completion_tokens,
    )
    rows: list[dict[str, Any]] = []

    for item in queries:
        retrieval_start = len(timed_retriever.events)
        generation_start = len(answer_provider.events)
        verification_start = len(verifier.events)
        question_verification_start = len(question_verifier.events)
        verifier_provider_start = len(verifier.verifier.provider.events)
        started = time.perf_counter()
        response: AnswerGenerationResponse | None = None
        error: Exception | None = None
        try:
            response = service.answer(
                RetrievalRequest(query=item["query"], top_k=TOP_K)
            )
        except Exception as exc:  # noqa: BLE001 - record any per-query pipeline failure
            error = exc
        total_ms = (time.perf_counter() - started) * 1_000

        retrieval_events = timed_retriever.events[retrieval_start:]
        generation_events = answer_provider.events[generation_start:]
        verification_events = verifier.events[verification_start:]
        question_verification_events = question_verifier.events[
            question_verification_start:
        ]
        verifier_provider_events = verifier.verifier.provider.events[
            verifier_provider_start:
        ]
        retrieval_ms = sum(event["latency_ms"] for event in retrieval_events)
        generation_ms = sum(event["latency_ms"] for event in generation_events)
        verification_ms = sum(event["latency_ms"] for event in verification_events)
        question_verification_ms = sum(
            event["latency_ms"] for event in question_verification_events
        )

        retrieval_response = (
            response.retrieval
            if response is not None
            else timed_retriever.last_response
        )
        if response is not None:
            outcome = response.answer.status
        else:
            outcome = "error"

        final_citations = (
            list(
                dict.fromkeys(
                    evidence_id
                    for claim in response.answer.claims
                    for evidence_id in claim.evidence_ids
                )
            )
            if response is not None
            else []
        )
        attempted_citations = (
            response.citation_validation.cited_evidence_ids
            if response is not None and response.citation_validation is not None
            else []
        )
        semantic_verdicts = (
            [check.verdict for check in response.semantic_verification.checks]
            if response is not None and response.semantic_verification is not None
            else []
        )
        question_evidence_result = (
            getattr(response, "question_evidence_verification", None)
            if response is not None
            else None
        )
        question_evidence_decision = (
            getattr(response, "question_evidence_decision", None)
            if response is not None
            else None
        )
        gate_decision = response.evidence_decision if response is not None else None
        gate_evaluation_error: Exception | None = None
        if gate_decision is None and retrieval_response is not None:
            try:
                gate_decision = gate.evaluate(retrieval_response)
            except Exception as exc:  # noqa: BLE001 - preserve per-query diagnostics
                gate_evaluation_error = exc

        retrieval_succeeded = bool(
            retrieval_events
            and retrieval_events[-1].get("error_type") is None
            and retrieval_response is not None
        )
        error_stage = (
            classify_error_stage(
                retrieval_events,
                generation_events,
                verification_events,
            )
            if error is not None
            else None
        )
        top_results = (
            [
                {
                    "rank": hit.rank,
                    "chunk_id": hit.chunk_id,
                    "source": hit.metadata.get("source_path"),
                    "score": hit.score,
                    "score_type": hit.score_type,
                }
                for hit in retrieval_response.results
            ]
            if retrieval_response is not None
            else []
        )

        row = {
                "id": item["id"],
                "query": item["query"],
                "query_type": item["query_type"],
                "scope_source": item.get("scope_source"),
                "answerable": item["answerable"],
                "expected_answerability_reason": item.get("unanswerable_reason"),
                "outcome": outcome,
                "gate_status": gate_decision.status if gate_decision else None,
                "gate_reason": gate_decision.reason if gate_decision else None,
                "gate_top_score": gate_decision.top_score if gate_decision else None,
                "gate_evaluation_error_type": (
                    type(gate_evaluation_error).__name__
                    if gate_evaluation_error is not None
                    else None
                ),
                "retrieval_succeeded": retrieval_succeeded,
                "citation_validation_valid": (
                    response.citation_validation.valid
                    if response is not None and response.citation_validation is not None
                    else None
                ),
                "attempted_cited_evidence_ids": attempted_citations,
                "final_cited_evidence_ids": final_citations,
                "claim_count": len(response.answer.claims) if response is not None else 0,
                "claims": (
                    [
                        {
                            "text": claim.text,
                            "evidence_ids": claim.evidence_ids,
                        }
                        for claim in response.answer.claims
                    ]
                    if response is not None
                    else []
                ),
                "semantic_verdicts": semantic_verdicts,
                "question_evidence_verdict": (
                    question_evidence_result.verdict
                    if question_evidence_result is not None
                    else None
                ),
                "question_evidence_decision_valid": (
                    question_evidence_decision.valid
                    if question_evidence_decision is not None
                    else None
                ),
                "question_evidence_can_generate": (
                    question_evidence_decision.can_generate_answer
                    if question_evidence_decision is not None
                    else None
                ),
                "question_evidence_reason": (
                    question_evidence_decision.reason
                    if question_evidence_decision is not None
                    else None
                ),
                "abstention_reason": (
                    response.answer.abstention_reason
                    if response is not None
                    else None
                ),
                "error_stage": error_stage,
                "error_type": type(error).__name__ if error is not None else None,
                "error_message": str(error)[:500] if error is not None else None,
                "latency_ms": {
                    "retrieval": retrieval_ms,
                    "generation_provider": generation_ms,
                    "semantic_verification": verification_ms,
                    "question_evidence_verification": question_verification_ms,
                    "end_to_end": total_ms,
                },
                "provider_calls": {
                    "generation": len(generation_events),
                    "verification": len(verifier_provider_events),
                    "claim_verification": len(verification_events),
                    "question_evidence_verification": len(question_verification_events),
                },
                "top_results": top_results,
            }
        rows.append(row)
        if response is not None and on_faithfulness_input is not None:
            on_faithfulness_input(item["id"], response)
        if response is not None and on_answer_metrics_input is not None:
            on_answer_metrics_input(item["id"], response)
        if (
            retrieval_succeeded
            and retrieval_response is not None
            and on_context_metrics_input is not None
        ):
            on_context_metrics_input(item["id"], retrieval_response)
        if on_query_complete is not None:
            on_query_complete(row)
    return rows


def build_markdown_report(report: dict[str, Any]) -> str:
    answerability = report["answerability"]
    citations = report["citations"]
    latency = report["latency"]
    gate_test = report["evidence_gate"]["held_out_test"]
    lines = [
        "# End-to-end answer evaluation — dataset v4",
        "",
        f"- Timestamp (UTC): {report['run_timestamp_utc']}",
        f"- Source holdout: `{report['fold_id']}`",
        (f"- Test queries evaluated: {report['query_count']} "
        f"({report['answerable_query_count']} answerable, "
        f"{report['unanswerable_query_count']} unanswerable)"),
        f"- Evaluation mode: `{report['evaluation_mode']}`",
        f"- Answer model: `{report['answer_model']}`",
        f"- Semantic verifier model: `{report['verifier_model']}`",
        (f"- Evaluation-only gate: `{report['evidence_gate']['score_type']}` "
        f">= {report['evidence_gate']['threshold']:.6f}"),
        "",
        "## Answerability and abstention",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Answered | {answerability['answered_count']} |",
        f"| Abstained | {answerability['abstained_count']} |",
        f"| Pipeline errors | {answerability['error_count']} |",
        f"| Successful decision accuracy | {answerability['accuracy_on_successful_decisions']:.3f} |",
        f"| Balanced accuracy | {answerability['balanced_accuracy_on_successful_decisions']:.3f} |",
        (f"| Answered precision / recall / F1 | "
        f"{answerability['answered_precision']:.3f} / "
        f"{answerability['answered_recall']:.3f} / "
        f"{answerability['answered_f1']:.3f} |"),
        (f"| Abstention precision / recall / F1 | "
        f"{answerability['abstention_precision']:.3f} / "
        f"{answerability['abstention_recall']:.3f} / "
        f"{answerability['abstention_f1']:.3f} |"),
        f"| False acceptance rate | {answerability['false_acceptance_rate']:.3f} |",
        (f"| False abstention rate (errors count as non-answers) | "
        f"{answerability['false_abstention_rate_including_errors']:.3f} |"),
        "",
        ("Successful-decision metrics exclude pipeline errors; the false-abstention "
        "rate includes errors because no answer was delivered."),
        "",
        "## Citation alignment against v4 evidence spans",
        "",
        "| Metric | Value |",
        "|---|---:|",
        "| All-query citation precision | "
        + (
            f"{citations['all_query_citation_precision']:.3f} |"
            if citations["all_query_citation_precision"] is not None
            else "n/a |"
        ),
        "| Answerable-query citation precision | "
        + (
            f"{citations['answerable_query_citation_precision']:.3f} |"
            if citations["answerable_query_citation_precision"] is not None
            else "n/a |"
        ),
        (f"| Answerable-query citation recall | "
        f"{citations['answerable_query_citation_recall']:.3f} |"),
        (f"| Relevant cited chunks / total cited chunks | "
        f"{citations['relevant_cited_chunk_count']} / {citations['cited_chunk_count']} |"),
        (f"| Gold evidence spans covered / total | "
        f"{citations['gold_evidence_spans_covered']} / "
        f"{citations['gold_evidence_span_count']} |"),
        (f"| Unanswerable queries with citations | "
        f"{citations['unanswerable_queries_with_citations']} / "
        f"{report['unanswerable_query_count']} |"),
        "",
        "## Semantic verifier diagnostics",
        "",
        f"- Claims checked: {report['semantic_verification']['claim_count']}",
        (f"- Supported / contradicted / insufficient: "
        f"{report['semantic_verification']['supported']} / "
        f"{report['semantic_verification']['contradicted']} / "
        f"{report['semantic_verification']['insufficient']}"),
        (f"- Model-judged supported share: "
        f"{report['semantic_verification']['supported_share']:.3f}"),
        "",
        ("These verdicts are generated by the configured LLM verifier. They are "
        "not independent human labels or a proof of factual correctness."),
        "",
        "## Pre-generation question evidence sufficiency",
        "",
        f"- Verification attempts: {report['question_evidence_verification']['attempt_count']}",
        f"- Verdicts: {json.dumps(report['question_evidence_verification']['verdict_counts'], sort_keys=True)}",
        (
            f"- Generation allowed / blocked: "
            f"{report['question_evidence_verification']['generation_allowed_count']} / "
            f"{report['question_evidence_verification']['generation_blocked_count']}"
        ),
        f"- Verifier failures: {report['question_evidence_verification']['verification_failure_count']}",
        "",
        ("The pre-generation verifier is an LLM judgment over the original question "
         "and bounded passages. It is fail-closed on non-sufficient, malformed, or "
         "unverifiable results, but it is not a formal entailment proof."),
        "",
        "## Latency and operational behavior",
        "",
        "| Stage | Mean ms | Median ms | p95 ms | Samples |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage in (
        "retrieval",
        "question_evidence_verification",
        "generation_provider",
        "semantic_verification",
        "end_to_end",
    ):
        item = latency[stage]
        lines.append(
            f"| {stage} | {item['mean_ms']:.1f} | {item['median_ms']:.1f} | "
            f"{item['p95_ms']:.1f} | {item['samples']} |"
        )
    lines.extend(
        [
            "",
            f"- Generation provider calls: {report['provider_calls']['generation']}",
            f"- Total verifier provider calls: {report['provider_calls']['verification']}",
            f"- Pre-generation question verifier calls: {report['provider_calls']['question_evidence_verification']}",
            f"- Post-generation claim verifier calls: {report['provider_calls']['claim_verification']}",
            f"- Error stages: {json.dumps(report['error_stage_counts'], sort_keys=True)}",
            f"- Gate decisions: {json.dumps(report['gate_reason_counts'], sort_keys=True)}",
            "",
            "## Evaluation-only gate policy",
            "",
            f"- Calibration queries: {report['evidence_gate']['calibration_query_count']}",
            (f"- Calibration best in-sample balanced accuracy: "
            f"{report['evidence_gate']['calibration_diagnostic']['best_in_sample_balanced_accuracy']:.3f}"),
            f"- Held-out gate queries with successful retrieval: {gate_test['query_count']}",
            f"- Retrieval failures excluded from gate score: {report['retrieval_error_count']}",
            f"- Held-out gate balanced accuracy: {gate_test['balanced_accuracy']:.3f}",
            f"- Held-out answerable acceptance: {gate_test['answerable_acceptance']:.3f}",
            f"- Held-out unanswerable rejection: {gate_test['unanswerable_rejection']:.3f}",
            "",
            ("The score threshold is derived from the calibration source group and "
            "applied unchanged to the held-out source group. It exists only inside "
            "this evaluation; it is not written to runtime configuration."),
            "",
            "## Limitations",
            "",
            report["limitations"],
            "",
            "See the JSON report for per-query answers, citations, errors, and latency.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--fold-id", choices=("fold_a", "fold_b"), default="fold_a")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--answer-model", default=None)
    parser.add_argument("--verifier-model", default=None)
    parser.add_argument("--max-completion-tokens", type=int, default=1_200)
    parser.add_argument("--verifier-max-completion-tokens", type=int, default=1_200)
    parser.add_argument("--max-context-characters", type=int, default=12_000)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--checkpoint-json",
        type=Path,
        default=None,
        help="Per-query checkpoint path (defaults beside --output-json)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore and replace any existing checkpoint instead of resuming it",
    )
    parser.add_argument(
        "--faithfulness-inputs-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional JSONL sidecar for exact retrieved passage text on answered "
            "queries; keep this source-text artifact local and untracked"
        ),
    )
    parser.add_argument(
        "--answer-metrics-inputs-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional JSONL sidecar for completed generated answers used by "
            "Answer Relevancy/Correctness; keep this artifact local and untracked"
        ),
    )
    parser.add_argument(
        "--context-metrics-inputs-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional JSONL sidecar for the exact top-k retrieved passages, "
            "including abstained queries; keep this source-text artifact local and untracked"
        ),
    )
    args = parser.parse_args(argv)

    if args.max_queries is not None and args.max_queries < 2:
        parser.error("--max-queries must be at least 2")
    if not 1 <= args.max_completion_tokens <= 8_192:
        parser.error("--max-completion-tokens must be between 1 and 8,192")
    if not 1 <= args.verifier_max_completion_tokens <= 8_192:
        parser.error("--verifier-max-completion-tokens must be between 1 and 8,192")
    if not 1 <= args.max_context_characters <= 100_000:
        parser.error("--max-context-characters must be between 1 and 100,000")

    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    output_json = args.output_json if args.output_json.is_absolute() else ROOT / args.output_json
    output_md = args.output_md if args.output_md.is_absolute() else ROOT / args.output_md
    checkpoint_json = (
        args.checkpoint_json
        if args.checkpoint_json is not None and args.checkpoint_json.is_absolute()
        else ROOT / args.checkpoint_json
        if args.checkpoint_json is not None
        else output_json.with_suffix(".checkpoint.json")
    )
    dataset = load_evaluation_dataset(dataset_path)
    if dataset["version"] != "4.0.0":
        parser.error("End-to-end answer evaluation currently requires retrieval dataset v4.0.0")

    folds = dataset["external_corpus"]["folds"]
    fold = next((item for item in folds if item["fold_id"] == args.fold_id), None)
    if fold is None:
        parser.error(f"Fold {args.fold_id!r} is not declared in the dataset")

    calibration_sources = set(fold["calibration_source_documents"])
    test_sources = set(fold["test_source_documents"])
    calibration_queries = [
        item for item in dataset["queries"]
        if item.get("scope_source") in calibration_sources
    ]
    test_queries = [
        item for item in dataset["queries"]
        if item.get("scope_source") in test_sources
    ]
    selected_queries = select_balanced_queries(test_queries, args.max_queries)

    documents = load_documents(dataset["documents"])
    evidence_by_query = resolve_evidence_labels(dataset, documents)
    common_paths, calibration_paths, test_paths = build_source_split_document_paths(
        dataset["documents"],
        fold,
    )

    model_name = os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL)
    device = os.getenv("EMBEDDING_DEVICE", "cpu")
    encoder = SentenceTransformerEncoder(
        model_name=model_name,
        device=device,
        batch_size=BATCH_SIZE,
        query_instruction=(
            DEFAULT_QUERY_INSTRUCTION
            if model_name == DEFAULT_EMBEDDING_MODEL
            else None
        ),
    )
    calibration_chunks = chunk_document_paths(documents, calibration_paths, encoder)
    test_chunks = chunk_document_paths(documents, test_paths, encoder)
    validate_chunk_label_separation(
        calibration_queries,
        evidence_by_query,
        calibration_chunks,
    )
    validate_chunk_label_separation(
        test_queries,
        evidence_by_query,
        test_chunks,
    )

    calibration_client, calibration_retrievers = build_retriever_bundle(
        calibration_chunks,
        encoder,
        collection_name=f"answer_eval_{args.fold_id}_calibration",
    )
    test_client, test_retrievers = build_retriever_bundle(
        test_chunks,
        encoder,
        collection_name=f"answer_eval_{args.fold_id}_test",
    )

    try:
        calibration_retriever = calibration_retrievers["hybrid_rrf"]
        calibration_score_rows: list[dict[str, Any]] = []
        for item in calibration_queries:
            response = calibration_retriever.retrieve(
                RetrievalRequest(query=item["query"], top_k=TOP_K)
            )
            calibration_score_rows.append(
                {
                    "id": item["id"],
                    "answerable": item["answerable"],
                    "top_results": [
                        {
                            "score": hit.score,
                            "score_type": hit.score_type,
                        }
                        for hit in response.results
                    ],
                }
            )

        calibration_diagnostic = summarize_score_thresholds(calibration_score_rows)
        threshold = calibration_diagnostic["best_in_sample_threshold"]
        score_type = calibration_diagnostic["score_type"]
        if threshold is None or score_type != "rrf":
            raise RuntimeError(
                "Calibration did not produce a single finite RRF score threshold"
            )

        answer_model = (
            args.answer_model
            or os.getenv("GROQ_ANSWER_MODEL")
            or os.getenv("GROQ_MODEL")
            or DEFAULT_GROQ_MODEL
        )
        verifier_model = (
            args.verifier_model
            or os.getenv("GROQ_ANSWER_VERIFIER_MODEL")
            or os.getenv("GROQ_VERIFIER_MODEL")
            or DEFAULT_GROQ_MODEL
        )
        checkpoint_config = {
            "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "dataset_version": dataset["version"],
            "fold_id": args.fold_id,
            "query_ids": [item["id"] for item in selected_queries],
            "embedding_model": encoder.model_name,
            "device": device,
            "answer_model": answer_model,
            "verifier_model": verifier_model,
            "max_context_characters": args.max_context_characters,
            "max_completion_tokens": args.max_completion_tokens,
            "verifier_max_completion_tokens": args.verifier_max_completion_tokens,
            "answer_pipeline_version": "question-evidence-v1",
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "faithfulness_input_schema": (
                FAITHFULNESS_INPUT_SCHEMA_VERSION
                if args.faithfulness_inputs_jsonl is not None
                else None
            ),
            "context_metrics_input_schema": (
                CONTEXT_INPUT_SCHEMA_VERSION
                if args.context_metrics_inputs_jsonl is not None
                else None
            ),
            "answer_metrics_input_schema": (
                ANSWER_METRICS_INPUT_SCHEMA_VERSION
                if args.answer_metrics_inputs_jsonl is not None
                else None
            ),
        }
        try:
            completed_by_id = (
                {}
                if args.fresh
                else load_checkpoint(checkpoint_json, config=checkpoint_config)
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.fresh or not checkpoint_json.exists():
            save_checkpoint(
                checkpoint_json,
                config=checkpoint_config,
                rows=[],
            )
        resumed_query_count = len(completed_by_id)

        faithfulness_export_path: Path | None = None
        faithfulness_exported_ids: set[str] = set()
        context_export_path: Path | None = None
        context_exported_ids: set[str] = set()
        answer_metrics_export_path: Path | None = None
        answer_metrics_exported_ids: set[str] = set()
        faithfulness_export_metadata = {
            "dataset_sha256": checkpoint_config["dataset_sha256"],
            "dataset_version": dataset["version"],
            "fold_id": args.fold_id,
            "query_ids": [item["id"] for item in selected_queries],
            "embedding_model": encoder.model_name,
            "answer_model": answer_model,
            "verifier_model": verifier_model,
            "max_context_characters": args.max_context_characters,
            "max_passages": 8,
            "top_k": TOP_K,
        }
        if args.faithfulness_inputs_jsonl is not None:
            faithfulness_export_path = (
                args.faithfulness_inputs_jsonl
                if args.faithfulness_inputs_jsonl.is_absolute()
                else ROOT / args.faithfulness_inputs_jsonl
            )
            faithfulness_export_path.parent.mkdir(parents=True, exist_ok=True)
            header = {
                "record_type": "metadata",
                "schema_version": FAITHFULNESS_INPUT_SCHEMA_VERSION,
                "metadata": faithfulness_export_metadata,
            }
            if args.fresh and faithfulness_export_path.exists():
                raise ValueError(
                    "--fresh cannot reuse an existing faithfulness JSONL export; "
                    "choose a new --faithfulness-inputs-jsonl path"
                )
            if faithfulness_export_path.exists():
                with faithfulness_export_path.open(encoding="utf-8") as handle:
                    first_line = handle.readline()
                    try:
                        existing_header = json.loads(first_line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            "Existing faithfulness JSONL export has an invalid header"
                        ) from exc
                    if existing_header != header:
                        raise ValueError(
                            "Existing faithfulness JSONL export metadata does not "
                            "match this evaluation run; choose a new output path"
                        )
                    for line in handle:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        if record.get("record_type") != "sample":
                            raise ValueError(
                                "Faithfulness JSONL export contains an unknown record type"
                            )
                        faithfulness_exported_ids.add(str(record.get("sample_id", "")))
            else:
                faithfulness_export_path.write_text(
                    json.dumps(header, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            completed_answered_ids = {
                query_id
                for query_id, row in completed_by_id.items()
                if row.get("outcome") == "answered"
            }
            missing_completed_exports = (
                completed_answered_ids - faithfulness_exported_ids
            )
            if missing_completed_exports:
                raise ValueError(
                    "The checkpoint contains answered rows without exact context "
                    "exports. Re-run with --fresh and a new checkpoint/output path; "
                    f"missing sample IDs: {sorted(missing_completed_exports)}"
                )
            orphaned_exports = faithfulness_exported_ids - completed_answered_ids
            if orphaned_exports:
                raise ValueError(
                    "The faithfulness JSONL export contains samples that are absent "
                    "from the matching checkpoint. Choose a new output path and "
                    f"restart with --fresh; orphaned sample IDs: {sorted(orphaned_exports)}"
                )

        answer_metrics_metadata = {
            "dataset_sha256": checkpoint_config["dataset_sha256"],
            "dataset_version": dataset["version"],
            "fold_id": args.fold_id,
            "query_ids": [item["id"] for item in selected_queries],
            "embedding_model": encoder.model_name,
            "answer_model": answer_model,
            "verifier_model": verifier_model,
        }
        if args.answer_metrics_inputs_jsonl is not None:
            answer_metrics_export_path = (
                args.answer_metrics_inputs_jsonl
                if args.answer_metrics_inputs_jsonl.is_absolute()
                else ROOT / args.answer_metrics_inputs_jsonl
            )
            answer_metrics_export_path.parent.mkdir(parents=True, exist_ok=True)
            answer_metrics_header = {
                "record_type": "metadata",
                "schema_version": ANSWER_METRICS_INPUT_SCHEMA_VERSION,
                "metadata": answer_metrics_metadata,
            }
            if args.fresh and answer_metrics_export_path.exists():
                raise ValueError(
                    "--fresh cannot reuse an existing answer-metrics JSONL export; "
                    "choose a new --answer-metrics-inputs-jsonl path"
                )
            if answer_metrics_export_path.exists():
                with answer_metrics_export_path.open(encoding="utf-8") as handle:
                    try:
                        existing_answer_metrics_header = json.loads(handle.readline())
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            "Existing answer-metrics JSONL export has an invalid header"
                        ) from exc
                    if existing_answer_metrics_header != answer_metrics_header:
                        raise ValueError(
                            "Existing answer-metrics export metadata does not match "
                            "this run; choose a new output path"
                        )
                    for line in handle:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        if record.get("record_type") != "sample":
                            raise ValueError(
                                "Answer-metrics JSONL export contains an unknown record type"
                            )
                        answer_metrics_exported_ids.add(str(record.get("sample_id", "")))
            else:
                answer_metrics_export_path.write_text(
                    json.dumps(answer_metrics_header, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            completed_answered_ids = {
                query_id
                for query_id, row in completed_by_id.items()
                if row.get("outcome") == "answered"
            }
            missing_answer_metrics = completed_answered_ids - answer_metrics_exported_ids
            if missing_answer_metrics:
                raise ValueError(
                    "The checkpoint contains answered rows without answer-metrics exports. "
                    "Re-run with --fresh and new output/checkpoint paths; missing IDs: "
                    f"{sorted(missing_answer_metrics)}"
                )
            orphaned_answer_metrics = answer_metrics_exported_ids - completed_answered_ids
            if orphaned_answer_metrics:
                raise ValueError(
                    "The answer-metrics export contains samples absent from the matching "
                    "checkpoint; choose a new output path and restart with --fresh. "
                    f"Orphaned IDs: {sorted(orphaned_answer_metrics)}"
                )

        context_export_metadata = {
            "dataset_sha256": checkpoint_config["dataset_sha256"],
            "dataset_version": dataset["version"],
            "split": "test",
            "fold_id": args.fold_id,
            "query_ids": [item["id"] for item in selected_queries],
            "embedding_model": encoder.model_name,
            "retriever": "hybrid_rrf",
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "top_k": TOP_K,
        }
        if args.context_metrics_inputs_jsonl is not None:
            context_export_path = (
                args.context_metrics_inputs_jsonl
                if args.context_metrics_inputs_jsonl.is_absolute()
                else ROOT / args.context_metrics_inputs_jsonl
            )
            context_export_path.parent.mkdir(parents=True, exist_ok=True)
            context_header = {
                "record_type": "metadata",
                "schema_version": CONTEXT_INPUT_SCHEMA_VERSION,
                "metadata": context_export_metadata,
            }
            if args.fresh and context_export_path.exists():
                raise ValueError(
                    "--fresh cannot reuse an existing context-metrics JSONL export; "
                    "choose a new --context-metrics-inputs-jsonl path"
                )
            if context_export_path.exists():
                with context_export_path.open(encoding="utf-8") as handle:
                    try:
                        existing_context_header = json.loads(handle.readline())
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            "Existing context-metrics JSONL export has an invalid header"
                        ) from exc
                    if existing_context_header != context_header:
                        raise ValueError(
                            "Existing context-metrics export metadata does not match "
                            "this run; choose a new output path"
                        )
                    for line in handle:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        if record.get("record_type") != "sample":
                            raise ValueError(
                                "Context-metrics JSONL export contains an unknown record type"
                            )
                        context_exported_ids.add(str(record.get("query_id", "")))
            else:
                context_export_path.write_text(
                    json.dumps(context_header, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            completed_retrieved_ids = {
                query_id
                for query_id, row in completed_by_id.items()
                if row.get("retrieval_succeeded") is True
            }
            missing_context_exports = completed_retrieved_ids - context_exported_ids
            if missing_context_exports:
                raise ValueError(
                    "The checkpoint contains successful retrievals without context "
                    "exports. Re-run with --fresh and a new checkpoint/output path; "
                    f"missing query IDs: {sorted(missing_context_exports)}"
                )
            orphaned_context_exports = context_exported_ids - completed_retrieved_ids
            if orphaned_context_exports:
                raise ValueError(
                    "The context-metrics export contains queries absent from the "
                    "matching checkpoint. Choose a new output path and restart with "
                    f"--fresh; orphaned query IDs: {sorted(orphaned_context_exports)}"
                )

        def export_faithfulness_input(
            sample_id: str,
            response: AnswerGenerationResponse,
        ) -> None:
            if faithfulness_export_path is None:
                return
            context = response.evidence_context
            if context is None:
                return
            sample = build_faithfulness_sample(
                sample_id=sample_id,
                answer_status=response.answer.status,
                user_input=context.question,
                answer_claims=[claim.text for claim in response.answer.claims],
                retrieved_passages=context.passages,
                dataset_version=dataset["version"],
                fold_id=args.fold_id,
                provider=response.provider or "groq",
                model=response.model or answer_model,
                embedding_model=encoder.model_name,
            )
            if sample is None or sample.sample_id in faithfulness_exported_ids:
                return
            record = {"record_type": "sample", **sample.model_dump(mode="json")}
            with faithfulness_export_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            faithfulness_exported_ids.add(sample.sample_id)

        def export_answer_metrics_input(
            sample_id: str,
            response: AnswerGenerationResponse,
        ) -> None:
            if answer_metrics_export_path is None or sample_id in answer_metrics_exported_ids:
                return
            question = (
                response.evidence_context.question
                if response.evidence_context is not None
                else response.retrieval.query
            )
            sample = build_answer_metrics_sample(
                sample_id=sample_id,
                answer_status=response.answer.status,
                user_input=question,
                answer_claims=[claim.text for claim in response.answer.claims],
                dataset_version=dataset["version"],
                dataset_sha256=checkpoint_config["dataset_sha256"],
                fold_id=args.fold_id,
                provider=response.provider or "groq",
                model=response.model or answer_model,
                verifier_model=verifier_model,
                embedding_model=encoder.model_name,
            )
            if sample is None:
                return
            record = {"record_type": "sample", **sample.model_dump(mode="json")}
            with answer_metrics_export_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            answer_metrics_exported_ids.add(sample.sample_id)

        def export_context_metrics_input(
            query_id: str,
            retrieval: RetrievalResponse,
        ) -> None:
            if context_export_path is None or query_id in context_exported_ids:
                return
            sample = build_context_retrieval_sample(
                query_id=query_id,
                fold_id=args.fold_id,
                retrieval=retrieval,
                max_passages=TOP_K,
            )
            record = {"record_type": "sample", **sample.model_dump(mode="json")}
            with context_export_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            context_exported_ids.add(sample.query_id)

        def checkpoint_completed_query(row: dict[str, Any]) -> None:
            completed_by_id[row["id"]] = row
            ordered_rows = [
                completed_by_id[item["id"]]
                for item in selected_queries
                if item["id"] in completed_by_id
            ]
            save_checkpoint(
                checkpoint_json,
                config=checkpoint_config,
                rows=ordered_rows,
            )
            print(
                f"[{args.fold_id}] checkpointed {len(completed_by_id)} / "
                f"{len(selected_queries)} queries",
                flush=True,
            )

        pending_queries = [
            item for item in selected_queries if item["id"] not in completed_by_id
        ]
        print(
            f"[{args.fold_id}] resuming {resumed_query_count} completed queries; "
            f"{len(pending_queries)} remaining",
            flush=True,
        )
        gate = EvidenceSufficiencyGate({"rrf": float(threshold)})
        # Use the exact retrieval results consumed by AnswerGenerationService
        # for the held-out gate diagnostic; do not add a second retrieval pass.
        answer_retriever = test_retrievers["hybrid_rrf"]
        timed_answer_provider: TimedProvider
        timed_verifier: TimedClaimVerifier
        with (
            GroqChatCompletionProvider(model=answer_model) as answer_provider,
            GroqChatCompletionProvider(model=verifier_model) as verifier_provider,
        ):
            timed_answer_provider = TimedProvider(answer_provider)
            timed_verifier_provider = TimedProvider(verifier_provider)
            semantic_verifier = LLMClaimEvidenceVerifier(
                timed_verifier_provider,
                max_completion_tokens=args.verifier_max_completion_tokens,
            )
            timed_verifier = TimedClaimVerifier(semantic_verifier)
            if pending_queries:
                run_test_queries(
                    pending_queries,
                    retriever=answer_retriever,
                    gate=gate,
                    answer_provider=timed_answer_provider,
                    verifier=timed_verifier,
                    evidence_by_query=evidence_by_query,
                    max_completion_tokens=args.max_completion_tokens,
                    max_context_characters=args.max_context_characters,
                    on_query_complete=checkpoint_completed_query,
                    on_faithfulness_input=(
                        export_faithfulness_input
                        if faithfulness_export_path is not None
                        else None
                    ),
                    on_context_metrics_input=(
                        export_context_metrics_input
                        if context_export_path is not None
                        else None
                    ),
                    on_answer_metrics_input=(
                        export_answer_metrics_input
                        if answer_metrics_export_path is not None
                        else None
                    ),
                )

        rows = [completed_by_id[item["id"]] for item in selected_queries]

        # The service retrievals are the canonical per-query records. Do not
        # score retrieval failures as gate rejections: they are operational errors,
        # not evidence-gate decisions. A successful empty result remains a valid
        # fail-closed no-candidate decision and is included.
        actual_gate_rows = [
            {
                "answerable": row["answerable"],
                "top_results": row["top_results"],
            }
            for row in rows
            if row["retrieval_succeeded"]
        ]
        held_out_gate_policy = evaluate_threshold_policy(
            actual_gate_rows,
            threshold=float(threshold),
            score_type=score_type,
        )
        chunks_by_id = {chunk.chunk_id: chunk for chunk in test_chunks}
        answerability = answerability_metrics(rows)
        citations = citation_metrics(rows, evidence_by_query, chunks_by_id)
        semantic_metrics = semantic_verification_metrics(rows)
        latency = {
            "retrieval": summarize_latency(
                [row["latency_ms"]["retrieval"] for row in rows]
            ),
            "question_evidence_verification": summarize_latency(
                [
                    row["latency_ms"]["question_evidence_verification"]
                    for row in rows
                    if row["provider_calls"]["question_evidence_verification"]
                ]
            ),
            "generation_provider": summarize_latency(
                [
                    row["latency_ms"]["generation_provider"]
                    for row in rows
                    if row["provider_calls"]["generation"]
                ]
            ),
            "semantic_verification": summarize_latency(
                [
                    row["latency_ms"]["semantic_verification"]
                    for row in rows
                    if row["provider_calls"]["claim_verification"]
                ]
            ),
            "end_to_end": summarize_latency(
                [row["latency_ms"]["end_to_end"] for row in rows]
            ),
        }
        gate_reasons = Counter(
            row["gate_reason"] or ("pipeline_error" if row["outcome"] == "error" else "unavailable")
            for row in rows
        )
        error_stages = Counter(
            row["error_stage"] for row in rows if row["error_stage"] is not None
        )
        generation_calls = sum(row["provider_calls"]["generation"] for row in rows)
        verification_calls = sum(row["provider_calls"]["verification"] for row in rows)
        claim_verification_calls = sum(
            row["provider_calls"]["claim_verification"] for row in rows
        )
        question_evidence_verification_calls = sum(
            row["provider_calls"]["question_evidence_verification"]
            for row in rows
        )
        question_evidence_verdict_counts = Counter(
            row["question_evidence_verdict"]
            for row in rows
            if row["question_evidence_verdict"] is not None
        )
        question_evidence_allowed_count = sum(
            row["question_evidence_can_generate"] is True for row in rows
        )
        question_evidence_blocked_count = sum(
            row["question_evidence_decision_valid"] is True
            and row["question_evidence_can_generate"] is False
            for row in rows
        )
        question_evidence_failure_count = sum(
            row["question_evidence_reason"]
            in {
                "verifier_not_configured",
                "verifier_failed",
                "invalid_evidence_reference",
            }
            for row in rows
        )
        answerable_count = sum(bool(item["answerable"]) for item in selected_queries)
        unanswerable_count = len(selected_queries) - answerable_count
        limitations = (
            "Dataset v4 provides provisional answerability labels and exact source evidence spans, "
            "but it does not provide canonical natural-language answer keys. Answerability accuracy "
            "therefore measures whether the pipeline answered or abstained, not exact answer wording "
            "or completeness. Citation precision/recall measure alignment with the annotated source "
            "spans, not full factual correctness. Semantic-verification verdicts are model judgments, "
            "not independent human labels. The v4 labels are project-authored and AI-audited; they "
            "are not independent human annotations. The RRF gate threshold is calibrated only inside "
            "this evaluation process and is not a production setting."
        )
        report = {
            "dataset_version": dataset["version"],
            "fold_id": args.fold_id,
            "evaluation_mode": "smoke" if args.max_queries is not None else "full_held_out",
            "run_timestamp_utc": datetime.now(UTC).isoformat(),
            "query_count": len(rows),
            "resumed_query_count": resumed_query_count,
            "answerable_query_count": answerable_count,
            "unanswerable_query_count": unanswerable_count,
            "common_development_documents": common_paths,
            "calibration_documents": sorted(calibration_sources),
            "test_documents": sorted(test_sources),
            "embedding_model": encoder.model_name,
            "device": device,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "max_passages": 8,
            "max_context_characters": args.max_context_characters,
            "max_completion_tokens": args.max_completion_tokens,
            "verifier_max_completion_tokens": args.verifier_max_completion_tokens,
            "answer_model": answer_model,
            "verifier_model": verifier_model,
            "provider": "groq",
            "retrieval_success_count": sum(
                row["retrieval_succeeded"] for row in rows
            ),
            "retrieval_error_count": sum(
                not row["retrieval_succeeded"] for row in rows
            ),
            "provider_calls": {
                "generation": generation_calls,
                "verification": verification_calls,
                "total": generation_calls + verification_calls,
                "claim_verification": claim_verification_calls,
                "question_evidence_verification": question_evidence_verification_calls,
            },
            "evidence_gate": {
                "score_type": score_type,
                "threshold": float(threshold),
                "calibration_query_count": len(calibration_queries),
                "calibration_diagnostic": calibration_diagnostic,
                "held_out_test": held_out_gate_policy,
                "production_thresholds_modified": False,
            },
            "answerability": answerability,
            "citations": citations,
            "question_evidence_verification": {
                "attempt_count": question_evidence_verification_calls,
                "verdict_counts": dict(question_evidence_verdict_counts),
                "generation_allowed_count": question_evidence_allowed_count,
                "generation_blocked_count": question_evidence_blocked_count,
                "verification_failure_count": question_evidence_failure_count,
            },
            "semantic_verification": semantic_metrics,
            "latency": latency,
            "gate_reason_counts": dict(gate_reasons),
            "error_stage_counts": dict(error_stages),
            "limitations": limitations,
            "queries": rows,
        }
    finally:
        calibration_client.close()
        test_client.close()

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown = build_markdown_report(report)
    output_md.write_text(markdown, encoding="utf-8")
    checkpoint_json.unlink(missing_ok=True)
    print(markdown)
    print(f"JSON report: {output_json}")
    print(f"Markdown report: {output_md}")


if __name__ == "__main__":
    main()
