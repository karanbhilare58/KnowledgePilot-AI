"""Compare dense, BM25, and hybrid retrieval on one shared evaluation set.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.run_hybrid_benchmark

All three methods use the same source documents, BGE-tokenized chunks, query
wording, and strict evidence-span labels. This is still a small smoke benchmark,
not a representative production relevance evaluation.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from backend.ingestion.chunking import chunk_document
from backend.ingestion.embedding import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
    embed_and_upsert_chunks,
)
from backend.ingestion.normalization import normalize_document
from backend.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalRequest,
)
from backend.retrieval.hybrid import RetrievalComponent
from backend.vectorstore import QdrantVectorStore
from experiments.chunking.run_benchmark import load_benchmark_config, load_documents

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "experiments/retrieval/hybrid_results.md"
JSON_PATH = ROOT / "experiments/retrieval/hybrid_results.json"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 5
CANDIDATE_K = 10
BATCH_SIZE = 16
RRF_K = 60


def evaluate_retriever(
    retriever: RetrievalComponent,
    documents: dict[str, Any],
    queries: list[dict[str, str]],
) -> dict[str, Any]:
    """Measure evidence-span retrieval quality and end-to-end query latency."""

    reciprocal_ranks: list[float] = []
    hit_counts = {1: 0, 3: 0, 5: 0}
    latencies_ms: list[float] = []
    query_results: list[dict[str, Any]] = []

    for item in queries:
        source = item["source"]
        document = documents[source]
        evidence_start = document.content.find(item["evidence"])
        if evidence_start < 0:
            raise ValueError(
                f"Evidence string not found after normalization in {source}"
            )
        evidence_end = evidence_start + len(item["evidence"])

        started = time.perf_counter()
        response = retriever.retrieve(
            RetrievalRequest(query=item["query"], top_k=TOP_K)
        )
        latencies_ms.append((time.perf_counter() - started) * 1_000)

        relevant_rank: int | None = None
        top_results: list[dict[str, Any]] = []
        for hit in response.results:
            contains_evidence = (
                hit.metadata.get("source_path") == source
                and hit.start_char <= evidence_start
                and hit.end_char >= evidence_end
            )
            top_results.append(
                {
                    "rank": hit.rank,
                    "source": hit.metadata.get("source_path"),
                    "chunk_index": hit.chunk_index,
                    "score": round(hit.score, 6),
                    "score_type": hit.score_type,
                    "contains_gold_evidence": contains_evidence,
                }
            )
            if contains_evidence and relevant_rank is None:
                relevant_rank = hit.rank

        reciprocal_ranks.append(
            1 / relevant_rank if relevant_rank is not None else 0.0
        )
        for cutoff in hit_counts:
            if relevant_rank is not None and relevant_rank <= cutoff:
                hit_counts[cutoff] += 1

        query_results.append(
            {
                "query": item["query"],
                "gold_source": source,
                "relevant_rank": relevant_rank,
                "latency_ms": round(latencies_ms[-1], 3),
                "top_results": top_results,
            }
        )

    count = len(queries)
    sorted_latencies = sorted(latencies_ms)
    p95_index = min(count - 1, max(0, int(0.95 * count + 0.999999) - 1))
    return {
        "query_count": count,
        "hit_at_1": hit_counts[1] / count,
        "hit_at_3": hit_counts[3] / count,
        "hit_at_5": hit_counts[5] / count,
        "mrr_at_5": sum(reciprocal_ranks) / count,
        "mean_latency_ms": statistics.mean(latencies_ms),
        "p95_latency_ms": sorted_latencies[p95_index],
        "queries": query_results,
    }


def build_report(result: dict[str, Any]) -> str:
    lines = [
        "# Retrieval experiment 02 — Dense vs. BM25 vs. Hybrid RRF",
        "",
        "## Shared configuration",
        "",
        f"- Embedding model: `{result['model_name']}`",
        f"- Embedding dimension: {result['embedding_dimension']}",
        f"- Chunk size / overlap: {result['chunk_size']} / {result['chunk_overlap']} BGE token spans",
        f"- Source documents: {result['document_count']}",
        f"- Indexed chunks: {result['chunk_count']}",
        f"- Labeled queries: {result['query_count']}",
        f"- Final top-k: {TOP_K}",
        f"- Hybrid candidate-k per branch: {CANDIDATE_K}",
        f"- RRF rank constant: {RRF_K}",
        "- All methods use the same normalized source text, BGE-tokenized chunks, and evidence labels.",
        "",
        "## Head-to-head results",
        "",
        "| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Mean latency (ms) | p95 latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("dense", "bm25", "hybrid_rrf"):
        metrics = result["methods"][method]
        lines.append(
            f"| {method} | {metrics['hit_at_1']:.3f} | "
            f"{metrics['hit_at_3']:.3f} | {metrics['hit_at_5']:.3f} | "
            f"{metrics['mrr_at_5']:.3f} | {metrics['mean_latency_ms']:.2f} | "
            f"{metrics['p95_latency_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "BM25 and dense retrieval use different relevance signals. BM25 rewards lexical overlap and is useful for exact terms, identifiers, and error strings. Dense retrieval uses BGE semantic similarity and can retrieve paraphrases with different wording. Reciprocal Rank Fusion combines their ranked lists using rank positions rather than comparing incomparable raw scores.",
            "",
            "The latency values include local query processing and, for dense retrieval, CPU embedding inference. They are measured on one local run and are not capacity or production latency guarantees. The p95 estimate is especially unstable with only nine questions.",
            "",
            "This corpus contains only six documents and nine manually labeled questions. The strict metric requires a retrieved chunk to fully contain its gold evidence span. Treat the results as a controlled integration comparison, not a production quality claim. Expand the corpus and labels before tuning the ranking configuration.",
            "",
            "## Per-query evidence ranks",
            "",
        ]
    )
    for query_index, query in enumerate(result["queries"]):
        lines.append(f"### {query['query']}")
        for method in ("dense", "bm25", "hybrid_rrf"):
            rank = result["methods"][method]["queries"][query_index][
                "relevant_rank"
            ]
            lines.append(
                f"- {method}: {f'rank {rank}' if rank is not None else 'not in top 5'}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    config = load_benchmark_config()
    documents = {
        source: normalize_document(
            document.model_copy(
                update={
                    "document_id": str(
                        uuid.uuid5(uuid.NAMESPACE_URL, f"knowledgepilot:{source}")
                    )
                }
            )
        )
        for source, document in load_documents(config["documents"]).items()
    }

    model_name = os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL)
    encoder = SentenceTransformerEncoder(
        model_name=model_name,
        device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        batch_size=BATCH_SIZE,
        query_instruction=(
            DEFAULT_QUERY_INSTRUCTION
            if model_name == DEFAULT_EMBEDDING_MODEL
            else None
        ),
    )
    chunks = [
        chunk
        for document in documents.values()
        for chunk in chunk_document(
            document,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            tokenizer=encoder.tokenizer,
        )
    ]

    qdrant = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(
        client=qdrant,
        collection_name="knowledgepilot_hybrid_benchmark",
        vector_size=encoder.dimension,
    )
    embed_and_upsert_chunks(chunks, encoder, vector_store, batch_size=BATCH_SIZE)

    dense = DenseRetriever(encoder, vector_store)
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(
        dense,
        bm25,
        candidate_k=CANDIDATE_K,
        rank_constant=RRF_K,
    )

    methods: dict[str, Any] = {}
    for name, retriever in (
        ("dense", dense),
        ("bm25", bm25),
        ("hybrid_rrf", hybrid),
    ):
        methods[name] = evaluate_retriever(
            retriever,
            documents,
            config["queries"],
        )

    result = {
        "model_name": encoder.model_name,
        "embedding_dimension": encoder.dimension,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "query_count": len(config["queries"]),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "rrf_rank_constant": RRF_K,
        "methods": methods,
        "queries": config["queries"],
    }

    REPORT_PATH.write_text(build_report(result), encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(build_report(result))
    print(f"\nSaved report: {REPORT_PATH.relative_to(ROOT)}")
    print(f"Saved raw results: {JSON_PATH.relative_to(ROOT)}")
    qdrant.close()


if __name__ == "__main__":
    main()