"""Compare hybrid retrieval with and without bounded LLM query refinement.

Run from the repository root after configuring GROQ_API_KEY:
    .venv/bin/python -m experiments.retrieval.run_query_refinement_evaluation

The default run uses the calibration split from evaluation dataset v4. Use the
held-out test split only after the refinement configuration has been frozen.
Each selected query triggers one baseline retrieval, one refinement model call,
and between one and three refined retrieval executions. This is a paid live
LLM evaluation; use --split and --max-queries to control its size.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from backend.generation.providers.base import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from backend.generation.providers.groq import GroqChatCompletionProvider
from backend.generation.query_refinement import LLMQueryRefiner
from backend.retrieval import QueryRefinementRetriever, RetrievalRequest
from backend.retrieval.schema import RetrievalResponse
from experiments.retrieval.evaluation_metrics import evaluate_ranked_hits
from experiments.retrieval.run_retrieval_evaluation import (
    BATCH_SIZE,
    CANDIDATE_K,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CUTOFFS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUERY_INSTRUCTION,
    ROOT,
    TOP_K,
    SentenceTransformerEncoder,
    aggregate_answerable,
    build_retriever_bundle,
    chunk_document_paths,
    load_documents,
    load_evaluation_dataset,
    resolve_evidence_labels,
    summarize_latency,
    validate_chunk_label_separation,
)

DEFAULT_DATASET = ROOT / "experiments/retrieval/evaluation_dataset_v4.json"
DEFAULT_REPORT = ROOT / "experiments/retrieval/query_refinement_v4_results.md"
DEFAULT_JSON = ROOT / "experiments/retrieval/query_refinement_v4_results.json"


class CountingRetriever:
    """Count the actual underlying retrieval executions for one strategy."""

    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever
        self.calls = 0

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.calls += 1
        return self.retriever.retrieve(request)


class CountingProvider:
    """Count application-level refinement completions without hiding errors."""

    def __init__(self, provider: Any) -> None:
        self.provider = provider
        self.calls = 0

    def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.calls += 1
        return self.provider.complete(request)


def evaluate_strategy(
    retriever: Any,
    queries: list[dict[str, Any]],
    evidence_by_query: dict[str, list[Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    latency_samples: list[float] = []
    query_rows: list[dict[str, Any]] = []

    for item in queries:
        request = RetrievalRequest(query=item["query"], top_k=TOP_K)
        started = time.perf_counter()
        response = retriever.retrieve(request)
        elapsed_ms = (time.perf_counter() - started) * 1_000

        metrics = evaluate_ranked_hits(
            response.results,
            evidence_by_query[item["id"]],
            cutoffs=CUTOFFS,
        )
        latency_samples.append(elapsed_ms)
        query_rows.append(
            {
                "id": item["id"],
                "query": item["query"],
                "query_type": item["query_type"],
                "answerable": item["answerable"],
                "returned_count": response.result_count,
                "metrics": {
                    key: value
                    for key, value in metrics.items()
                    if key not in {"gold_evidence_count", "retrieved_count"}
                },
                "latency_ms": elapsed_ms,
                "result_chunk_ids": [hit.chunk_id for hit in response.results],
                "result_score_types": sorted(
                    {hit.score_type for hit in response.results}
                ),
            }
        )

    answerable = [row for row in query_rows if row["answerable"]]
    unanswerable = [row for row in query_rows if not row["answerable"]]
    summary = {
        "query_count": len(query_rows),
        "answerable_query_count": len(answerable),
        "unanswerable_query_count": len(unanswerable),
        "quality_answerable_only": aggregate_answerable(
            [
                {
                    "answerable": row["answerable"],
                    "metrics": row["metrics"],
                }
                for row in query_rows
            ]
        ),
        "unanswerable_diagnostic": {
            "queries_with_candidates": sum(
                row["returned_count"] > 0 for row in unanswerable
            ),
            "query_count": len(unanswerable),
            "mean_returned_candidates": (
                statistics.mean(row["returned_count"] for row in unanswerable)
                if unanswerable
                else 0.0
            ),
        },
        "latency": summarize_latency(latency_samples),
        "queries": query_rows,
    }
    return summary, query_rows


def build_markdown_report(result: dict[str, Any]) -> str:
    baseline = result["methods"]["hybrid_rrf"]
    refined = result["methods"]["hybrid_rrf_refined"]
    quality_keys = ("hit_at_5", "recall_at_10", "ndcg_at_10", "mrr")
    lines = [
        "# Bounded query-refinement evaluation",
        "",
        f"Dataset: `{result['dataset_version']}`",
        f"Split: `{result['split']}`",
        (f"Queries: {result['query_count']} "
        f"({result['answerable_query_count']} answerable, "
        f"{result['unanswerable_query_count']} unanswerable)"),
        f"Refinement model: `{result['refinement_model']}`",
            f"Max alternatives: {result['max_refinements']}",
            f"Completion token budget: {result['max_completion_tokens']}",
        "",
        "## Paired strategy comparison",
        "",
        "| Metric | Hybrid RRF | Hybrid RRF + refinement | Delta |",
        "|---|---:|---:|---:|",
    ]
    for key in quality_keys:
        before = baseline["quality_answerable_only"][key]
        after = refined["quality_answerable_only"][key]
        lines.append(f"| {key} | {before:.3f} | {after:.3f} | {after - before:+.3f} |")
    baseline_latency = baseline["latency"]
    refined_latency = refined["latency"]
    lines.append(
        "| Latency (median / p95) | "
        f"{baseline_latency['median_ms']:.1f} / {baseline_latency['p95_ms']:.1f} ms | "
        f"{refined_latency['median_ms']:.1f} / {refined_latency['p95_ms']:.1f} ms | — |"
    )
    lines.extend(
        [
            "",
            "## Runtime budgets and observed calls",
            "",
            f"- Baseline retrieval executions: {baseline['retrieval_calls']}",
            f"- Refined retrieval executions: {refined['retrieval_calls']}",
            f"- Query-refinement model calls: {result['query_refinement_model_calls']}",
            ("- Configured maximum retrieval executions per query: "
            f"{1 + result['max_refinements']}"),
            "",
            "## Interpretation limits",
            "",
            ("Quality metrics are macro-averaged over answerable queries only. "
            "Unanswerable-query candidate counts are reported separately; retrieval "
            "returning candidates does not mean those candidates support an answer. "
            "Dataset relevance labels retain their existing provisional status. "
            "This run does not calibrate or enable the evidence sufficiency gate, "
            "and one run is not a production latency/SLO measurement."),
            "",
            "See the JSON report for per-query rankings, metrics, and timings.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--split",
        choices=("development", "calibration", "test", "all"),
        default="calibration",
    )
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--max-refinements", type=int, choices=(1, 2), default=2)
    parser.add_argument("--max-completion-tokens", type=int, default=1_024)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args(argv)

    if args.max_queries is not None and args.max_queries < 1:
        parser.error("--max-queries must be at least 1")
    if not 1 <= args.max_completion_tokens <= 4_096:
        parser.error("--max-completion-tokens must be between 1 and 4,096")

    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    report_path = args.report if args.report.is_absolute() else ROOT / args.report
    json_path = args.json if args.json.is_absolute() else ROOT / args.json
    dataset = load_evaluation_dataset(dataset_path)
    if dataset["version"] not in {"3.0.0", "4.0.0"}:
        parser.error(
            "Query-refinement evaluation requires dataset v3 or v4 with declared splits"
        )

    queries = [
        item
        for item in dataset["queries"]
        if args.split == "all" or item.get("split") == args.split
    ]
    if args.max_queries is not None:
        queries = queries[: args.max_queries]
    if not queries:
        parser.error(f"No queries found for split {args.split!r}")

    documents = load_documents(dataset["documents"])
    evidence_by_query = resolve_evidence_labels(dataset, documents)
    model_name = os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL)
    device = os.getenv("EMBEDDING_DEVICE", "cpu")
    encoder = SentenceTransformerEncoder(
        model_name=model_name,
        device=device,
        batch_size=BATCH_SIZE,
        query_instruction=(
            DEFAULT_QUERY_INSTRUCTION if model_name == DEFAULT_EMBEDDING_MODEL else None
        ),
    )
    chunks = chunk_document_paths(documents, dataset["documents"], encoder)
    validate_chunk_label_separation(queries, evidence_by_query, chunks)

    qdrant, retrievers = build_retriever_bundle(
        chunks,
        encoder,
        collection_name=f"query_refinement_{dataset['version'].replace('.', '_')}",
    )
    base = retrievers["hybrid_rrf"]
    baseline_counter = CountingRetriever(base)
    refined_counter = CountingRetriever(base)
    refinement_model = os.getenv("GROQ_REFINEMENT_MODEL") or os.getenv("GROQ_MODEL")

    try:
        # The same pinned corpus, chunking, query set, base retriever, and top-K
        # are used for both strategies. Model calls are limited to one per query.
        with GroqChatCompletionProvider(model=refinement_model) as provider:
            counted_provider = CountingProvider(provider)
            refiner = LLMQueryRefiner(
                counted_provider,
                max_completion_tokens=args.max_completion_tokens,
            )
            refined_retriever = QueryRefinementRetriever(
                refined_counter,
                refiner,
                max_refinements=args.max_refinements,
                candidate_k=CANDIDATE_K,
            )
            baseline, _ = evaluate_strategy(
                baseline_counter,
                queries,
                evidence_by_query,
            )
            refined, _ = evaluate_strategy(
                refined_retriever,
                queries,
                evidence_by_query,
            )
            refined["retrieval_calls"] = refined_counter.calls
            baseline["retrieval_calls"] = baseline_counter.calls
            result = {
                "dataset_version": dataset["version"],
                "split": args.split,
                "query_count": len(queries),
                "answerable_query_count": sum(item["answerable"] for item in queries),
                "unanswerable_query_count": sum(
                    not item["answerable"] for item in queries
                ),
                "embedding_model": encoder.model_name,
                "refinement_model": provider.model,
                "device": device,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "top_k": TOP_K,
                "candidate_k": CANDIDATE_K,
                "max_refinements": args.max_refinements,
                "max_completion_tokens": args.max_completion_tokens,
                "query_refinement_model_calls": counted_provider.calls,
                "methods": {
                    "hybrid_rrf": baseline,
                    "hybrid_rrf_refined": refined,
                },
                "label_limitations": dataset.get("label_policy", {}).get(
                    "limitations",
                    "Dataset labels are provisional; consult source manifest.",
                ),
                "notes": [
                    ("One measurement per query; timing is a local diagnostic, "
                    "not an SLO."),
                    "Answerable relevance metrics exclude unanswerable queries.",
                    "The evidence sufficiency gate was not configured or bypassed.",
                    ("Groq retries may cause more HTTP requests than the "
                    "application-level model-call count."),
                ],
            }
    finally:
        qdrant.close()

    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_markdown_report(result), encoding="utf-8")
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(build_markdown_report(result))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {report_path}")


if __name__ == "__main__":
    main()
