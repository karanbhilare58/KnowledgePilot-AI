"""Compare hybrid RRF retrieval before and after FlashRank reranking.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.run_reranking_benchmark

The reranker is applied only to the bounded candidate list produced by the
hybrid retriever. Both methods use identical source documents and evidence
labels; the benchmark reports quality and per-query latency separately.
"""

from __future__ import annotations

import json
import os
import re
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
    BGEReranker,
    BM25Retriever,
    DenseRetriever,
    FlashRankReranker,
    HybridRetriever,
    RerankingRetriever,
)
from backend.vectorstore import QdrantVectorStore
from experiments.chunking.run_benchmark import load_benchmark_config, load_documents
from experiments.retrieval.run_hybrid_benchmark import evaluate_retriever

ROOT = Path(__file__).resolve().parents[2]
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 5
CANDIDATE_K = 20
BATCH_SIZE = 16
RRF_K = 60


def build_report(result: dict[str, Any]) -> str:
    before = result["methods"]["hybrid_rrf"]
    after = result["methods"]["hybrid_reranked"]
    lines = [
        "# Retrieval experiment 03 — Hybrid RRF vs. cross-encoder reranking",
        "",
        "## Configuration",
        "",
        f"- Embedding model: `{result['embedding_model']}`",
        f"- Reranker backend: `{result['reranker_backend']}`",
        f"- Reranker: `{result['reranker_model']}`",
        f"- Source documents: {result['document_count']}",
        f"- Indexed chunks: {result['chunk_count']}",
        f"- Labeled queries: {result['query_count']}",
        f"- Hybrid candidate pool: up to {CANDIDATE_K} candidates",
        f"- Final top-k: {TOP_K}",
        f"- Reranker max input length: {result['reranker_max_length']} tokens",
        "",
        "## Before vs. after reranking",
        "",
        "| Metric | Hybrid RRF | Hybrid + reranker |",
        "|---|---:|---:|",
        f"| Hit@1 | {before['hit_at_1']:.3f} | {after['hit_at_1']:.3f} |",
        f"| Hit@3 | {before['hit_at_3']:.3f} | {after['hit_at_3']:.3f} |",
        f"| Hit@5 | {before['hit_at_5']:.3f} | {after['hit_at_5']:.3f} |",
        f"| MRR@5 | {before['mrr_at_5']:.3f} | {after['mrr_at_5']:.3f} |",
        f"| Mean latency (ms) | {before['mean_latency_ms']:.2f} | {after['mean_latency_ms']:.2f} |",
        f"| p95 latency (ms) | {before['p95_latency_ms']:.2f} | {after['p95_latency_ms']:.2f} |",
        "",
        "## What the reranker changes",
        "",
        "Hybrid RRF selects candidates using independent dense and lexical rankings. The cross-encoder then evaluates each query together with each candidate passage and reorders only that candidate pool. The output score is the reranker's relevance score, not a probability. `retrieval_score` preserves the original RRF score for debugging and comparison.",
        "",
        "The benchmark's strict success rule requires a returned chunk to fully contain the manually labeled evidence span. With only six source documents and nine queries, one question changes Hit@K by 0.111. A positive or negative metric movement is therefore only a smoke-test signal, not a reliable production conclusion.",
        "",
        "Latency includes hybrid retrieval and cross-encoder inference on the local CPU. Results are from one run and are not capacity guarantees. A larger candidate pool, longer passages, and a larger reranker increase inference cost.",
        "",
        "## Per-query evidence ranks",
        "",
    ]
    for query_index, query in enumerate(result["queries"]):
        before_query = before["queries"][query_index]
        after_query = after["queries"][query_index]
        lines.append(f"### {query['query']}")
        lines.append(
            f"- Hybrid RRF: {f'rank {before_query['relevant_rank']}' if before_query['relevant_rank'] is not None else 'not in top 5'}"
        )
        lines.append(
            f"- After reranking: {f'rank {after_query['relevant_rank']}' if after_query['relevant_rank'] is not None else 'not in top 5'}"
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

    embedding_model = os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL)
    encoder = SentenceTransformerEncoder(
        model_name=embedding_model,
        device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        batch_size=BATCH_SIZE,
        query_instruction=(
            DEFAULT_QUERY_INSTRUCTION
            if embedding_model == DEFAULT_EMBEDDING_MODEL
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
        collection_name="knowledgepilot_reranking_benchmark",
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
    reranker_backend = os.getenv("RERANKER_BACKEND", "flashrank").casefold()
    default_model = (
        "BAAI/bge-reranker-base"
        if reranker_backend == "bge"
        else "ms-marco-MiniLM-L-12-v2"
    )
    reranker_model = os.getenv("RERANKER_MODEL_NAME", default_model)
    model_slug = re.sub(
        r"[^a-z0-9]+",
        "_",
        f"{reranker_backend}_{reranker_model}".casefold(),
    ).strip("_")
    report_path = ROOT / f"experiments/retrieval/reranking_results_{model_slug}.md"
    json_path = ROOT / f"experiments/retrieval/reranking_results_{model_slug}.json"
    reranker_max_length = int(os.getenv("RERANKER_MAX_LENGTH", "512"))
    if reranker_backend == "flashrank":
        cross_encoder = FlashRankReranker(
            model_name=reranker_model,
            max_length=reranker_max_length,
            cache_dir=os.getenv("FLASHRANK_CACHE_DIR"),
        )
    elif reranker_backend == "bge":
        cross_encoder = BGEReranker(
            model_name=reranker_model,
            device=os.getenv("RERANKER_DEVICE", "cpu"),
            batch_size=int(os.getenv("BGE_RERANKER_BATCH_SIZE", "8")),
            max_length=reranker_max_length,
        )
    else:
        raise ValueError("RERANKER_BACKEND must be either 'flashrank' or 'bge'")
    reranked = RerankingRetriever(
        hybrid,
        cross_encoder,
        candidate_k=CANDIDATE_K,
    )

    methods = {
        "hybrid_rrf": evaluate_retriever(
            hybrid,
            documents,
            config["queries"],
        ),
        "hybrid_reranked": evaluate_retriever(
            reranked,
            documents,
            config["queries"],
        ),
    }
    result = {
        "embedding_model": encoder.model_name,
        "reranker_backend": reranker_backend,
        "reranker_model": reranker_model,
        "reranker_max_length": reranker_max_length,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "query_count": len(config["queries"]),
        "candidate_k": CANDIDATE_K,
        "top_k": TOP_K,
        "rrf_rank_constant": RRF_K,
        "methods": methods,
        "queries": config["queries"],
    }

    report = build_report(result)
    report_path.write_text(report, encoding="utf-8")
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(report)
    print(f"\nSaved report: {report_path.relative_to(ROOT)}")
    print(f"Saved raw results: {json_path.relative_to(ROOT)}")
    qdrant.close()


if __name__ == "__main__":
    main()