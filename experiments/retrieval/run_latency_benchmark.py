"""Profile retrieval stages and tune candidate depth for low query latency.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.run_latency_benchmark

The experiment uses a warm local BGE encoder and in-memory Qdrant. It compares
candidate_k values, reports warm-query latency percentiles, measures repeated
query embedding-cache hits, and breaks one hybrid request into stages.
Results are local diagnostics, not remote-service or production SLO claims.
"""

from __future__ import annotations

import json
import math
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
    CachedQueryEncoder,
    DenseRetriever,
    HybridRetriever,
    RetrievalRequest,
    RetrievalResponse,
)
from backend.retrieval.hybrid import RetrievalComponent
from backend.vectorstore import QdrantVectorStore
from experiments.chunking.run_benchmark import load_benchmark_config, load_documents

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "experiments/retrieval/latency_results.md"
JSON_PATH = ROOT / "experiments/retrieval/latency_results.json"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 5
CANDIDATE_DEPTHS = (5, 10, 20)
WARMUP_ROUNDS = 2
MEASURED_ROUNDS = 8
BATCH_SIZE = 16
RRF_K = 60


def percentile(values: list[float], percentile_value: float) -> float:
    """Return nearest-rank percentile for a non-empty list."""

    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile_value * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def summarize_latency(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(values) if values else 0.0,
        "median_ms": statistics.median(values) if values else 0.0,
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values) if values else 0.0,
        "max_ms": max(values) if values else 0.0,
        "samples": float(len(values)),
    }


def evaluate_quality(
    retriever: RetrievalComponent,
    documents: dict[str, Any],
    queries: list[dict[str, str]],
) -> dict[str, float]:
    """Evaluate strict evidence-span ranks and binary nDCG@5."""

    hit_counts = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks: list[float] = []
    ndcg_values: list[float] = []

    for item in queries:
        document = documents[item["source"]]
        evidence_start = document.content.find(item["evidence"])
        if evidence_start < 0:
            raise ValueError(
                f"Evidence string not found after normalization in {item['source']}"
            )
        evidence_end = evidence_start + len(item["evidence"])
        response = retriever.retrieve(
            RetrievalRequest(query=item["query"], top_k=TOP_K)
        )

        relevant_rank: int | None = None
        for hit in response.results:
            is_relevant = (
                hit.metadata.get("source_path") == item["source"]
                and hit.start_char <= evidence_start
                and hit.end_char >= evidence_end
            )
            if is_relevant and relevant_rank is None:
                relevant_rank = hit.rank

        reciprocal_ranks.append(
            1.0 / relevant_rank if relevant_rank is not None else 0.0
        )
        ndcg_values.append(
            1.0 / math.log2(relevant_rank + 1)
            if relevant_rank is not None
            else 0.0
        )
        for cutoff in hit_counts:
            if relevant_rank is not None and relevant_rank <= cutoff:
                hit_counts[cutoff] += 1

    count = len(queries)
    return {
        "hit_at_1": hit_counts[1] / count,
        "hit_at_3": hit_counts[3] / count,
        "hit_at_5": hit_counts[5] / count,
        "mrr_at_5": statistics.mean(reciprocal_ranks),
        "binary_ndcg_at_5": statistics.mean(ndcg_values),
    }


def measure_latency(
    retriever: RetrievalComponent,
    queries: list[dict[str, str]],
    *,
    warmup_rounds: int = WARMUP_ROUNDS,
    measured_rounds: int = MEASURED_ROUNDS,
) -> list[float]:
    """Warm each question, then record repeated end-to-end request latency."""

    requests = [
        RetrievalRequest(query=item["query"], top_k=TOP_K) for item in queries
    ]
    for _ in range(warmup_rounds):
        for request in requests:
            retriever.retrieve(request)

    samples: list[float] = []
    for _ in range(measured_rounds):
        for request in requests:
            started = time.perf_counter()
            retriever.retrieve(request)
            samples.append((time.perf_counter() - started) * 1_000)
    return samples


class TimedEncoder:
    def __init__(self, encoder: Any) -> None:
        self.encoder = encoder
        self.samples_ms: list[float] = []

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        started = time.perf_counter()
        vectors = self.encoder.embed_queries(queries)
        self.samples_ms.append((time.perf_counter() - started) * 1_000)
        return vectors


class TimedVectorStore:
    def __init__(self, store: QdrantVectorStore) -> None:
        self.store = store
        self.samples_ms: list[float] = []

    def search(self, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        results = self.store.search(*args, **kwargs)
        self.samples_ms.append((time.perf_counter() - started) * 1_000)
        return results


class TimedRetriever:
    def __init__(self, retriever: RetrievalComponent) -> None:
        self.retriever = retriever
        self.samples_ms: list[float] = []

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        started = time.perf_counter()
        response = self.retriever.retrieve(request)
        self.samples_ms.append((time.perf_counter() - started) * 1_000)
        return response


def build_report(result: dict[str, Any]) -> str:
    lines = [
        "# Retrieval experiment 04 — Latency profiling and candidate tuning",
        "",
        "## Environment and method",
        "",
        f"- Embedding model: `{result['embedding_model']}`",
        f"- Device: `{result['device']}`",
        f"- Documents / chunks: {result['document_count']} / {result['chunk_count']}",
        f"- Queries: {result['query_count']}",
        f"- Warm-up rounds per query: {result['warmup_rounds']}",
        f"- Measured rounds per query: {result['measured_rounds']}",
        "- Qdrant mode: in-memory local client",
        "- Latency excludes model startup and document indexing; it measures warm query execution.",
        "",
        "## Candidate depth: quality and speed",
        "",
        "| Candidate K per branch | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Binary nDCG@5 | Mean ms | p50 ms | p95 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate_k in CANDIDATE_DEPTHS:
        item = result["candidate_depths"][str(candidate_k)]
        quality = item["quality"]
        latency = item["latency"]
        lines.append(
            f"| {candidate_k} | {quality['hit_at_1']:.3f} | "
            f"{quality['hit_at_3']:.3f} | {quality['hit_at_5']:.3f} | "
            f"{quality['mrr_at_5']:.3f} | {quality['binary_ndcg_at_5']:.3f} | "
            f"{latency['mean_ms']:.2f} | {latency['median_ms']:.2f} | "
            f"{latency['p95_ms']:.2f} |"
        )

    stage = result["stage_profile"]
    lines.extend(
        [
            "",
            "## Stage profile (candidate_k=10, uncached query embeddings)",
            "",
            "| Stage | Mean ms | p95 ms |",
            "|---|---:|---:|",
            f"| Query embedding | {stage['embedding']['mean_ms']:.2f} | {stage['embedding']['p95_ms']:.2f} |",
            f"| Qdrant search | {stage['qdrant']['mean_ms']:.2f} | {stage['qdrant']['p95_ms']:.2f} |",
            f"| Dense mapping/overhead | {stage['dense_overhead']['mean_ms']:.2f} | {stage['dense_overhead']['p95_ms']:.2f} |",
            f"| BM25 retrieval | {stage['bm25']['mean_ms']:.2f} | {stage['bm25']['p95_ms']:.2f} |",
            f"| RRF/orchestration residual | {stage['fusion_residual']['mean_ms']:.2f} | {stage['fusion_residual']['p95_ms']:.2f} |",
            f"| Total hybrid retrieval | {stage['hybrid_total']['mean_ms']:.2f} | {stage['hybrid_total']['p95_ms']:.2f} |",
            "",
            "The RRF/orchestration residual is computed as total hybrid time minus measured dense and BM25 component time. It includes request-copying, fusion, response assembly, and timer noise; it is not a pure RRF kernel measurement.",
            "",
            "## Repeated-query embedding cache",
            "",
            f"- Cache capacity: {result['query_cache']['cache_info']['max_entries']} unique query embeddings",
            f"- Cache hits / misses: {result['query_cache']['cache_info']['hits']} / {result['query_cache']['cache_info']['misses']}",
            f"- Mean uncached hybrid latency: {result['query_cache']['uncached_latency']['mean_ms']:.2f} ms",
            f"- Mean cached hybrid latency: {result['query_cache']['cached_latency']['mean_ms']:.2f} ms",
            "",
            "The cache is process-local, bounded LRU, and stores SHA-256 keys plus embedding vectors (not raw query strings). It caches query embeddings only. Qdrant still applies authorization filters and retrieves current documents on every request. It helps repeated questions; it does not speed up unique queries after the cache is cold.",
            "",
            "## Interpretation and limitations",
            "",
            "Use the smallest candidate depth that preserves the required retrieval quality on a representative held-out set. A smaller candidate pool reduces vector-store payload transfer and fusion work, but may remove relevant evidence before fusion. Do not select the setting using this nine-query smoke set alone.",
            "",
            "The in-memory Qdrant results do not include network latency to a separate Qdrant server. This is a warm, single-process CPU diagnostic with a very small corpus; it is not a production p95 or concurrency benchmark. Measure the deployed API, Qdrant network, and concurrent load separately before claiming an SLA.",
            "",
        ]
    )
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
        collection_name="knowledgepilot_latency_benchmark",
        vector_size=encoder.dimension,
    )
    embed_and_upsert_chunks(chunks, encoder, vector_store, batch_size=BATCH_SIZE)
    bm25 = BM25Retriever(chunks)

    candidate_depths: dict[str, Any] = {}
    for candidate_k in CANDIDATE_DEPTHS:
        hybrid = HybridRetriever(
            DenseRetriever(encoder, vector_store),
            bm25,
            candidate_k=candidate_k,
            rank_constant=RRF_K,
        )
        quality = evaluate_quality(hybrid, documents, config["queries"])
        latency_samples = measure_latency(hybrid, config["queries"])
        candidate_depths[str(candidate_k)] = {
            "quality": quality,
            "latency": summarize_latency(latency_samples),
        }

    # Profile the individual stages for the largest tested candidate pool.
    timed_encoder = TimedEncoder(encoder)
    timed_store = TimedVectorStore(vector_store)
    timed_dense = TimedRetriever(DenseRetriever(timed_encoder, timed_store))
    timed_bm25 = TimedRetriever(bm25)
    profiled_hybrid = TimedRetriever(
        HybridRetriever(timed_dense, timed_bm25, candidate_k=10)
    )
    measure_latency(
        profiled_hybrid,
        config["queries"],
        warmup_rounds=1,
        measured_rounds=MEASURED_ROUNDS,
    )
    hybrid_samples = profiled_hybrid.samples_ms
    dense_samples = timed_dense.samples_ms
    bm25_samples = timed_bm25.samples_ms
    embedding_samples = timed_encoder.samples_ms
    qdrant_samples = timed_store.samples_ms
    dense_overhead = [
        max(0.0, dense - embedding - qdrant)
        for dense, embedding, qdrant in zip(
            dense_samples,
            embedding_samples,
            qdrant_samples,
        )
    ]
    fusion_residual = [
        max(0.0, hybrid - dense - bm25_time)
        for hybrid, dense, bm25_time in zip(
            hybrid_samples,
            dense_samples,
            bm25_samples,
        )
    ]
    stage_profile = {
        "embedding": summarize_latency(embedding_samples),
        "qdrant": summarize_latency(qdrant_samples),
        "dense_overhead": summarize_latency(dense_overhead),
        "bm25": summarize_latency(bm25_samples),
        "fusion_residual": summarize_latency(fusion_residual),
        "hybrid_total": summarize_latency(hybrid_samples),
    }

    # Compare cold misses against warm repeated questions with a bounded cache.
    cached_encoder = CachedQueryEncoder(encoder, max_entries=256)
    cached_hybrid = HybridRetriever(
        DenseRetriever(cached_encoder, vector_store),
        bm25,
        candidate_k=10,
        rank_constant=RRF_K,
    )
    uncached_latency = measure_latency(
        HybridRetriever(
            DenseRetriever(encoder, vector_store),
            bm25,
            candidate_k=max(CANDIDATE_DEPTHS),
            rank_constant=RRF_K,
        ),
        config["queries"],
        warmup_rounds=1,
        measured_rounds=MEASURED_ROUNDS,
    )
    cached_latency = measure_latency(
        cached_hybrid,
        config["queries"],
        warmup_rounds=1,
        measured_rounds=MEASURED_ROUNDS,
    )

    result = {
        "embedding_model": encoder.model_name,
        "device": device,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "query_count": len(config["queries"]),
        "warmup_rounds": WARMUP_ROUNDS,
        "measured_rounds": MEASURED_ROUNDS,
        "candidate_depths": candidate_depths,
        "stage_profile": stage_profile,
        "query_cache": {
            "cache_info": cached_encoder.cache_info(),
            "uncached_latency": summarize_latency(uncached_latency),
            "cached_latency": summarize_latency(cached_latency),
        },
    }

    report = build_report(result)
    REPORT_PATH.write_text(report, encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(report)
    print(f"\nSaved report: {REPORT_PATH.relative_to(ROOT)}")
    print(f"Saved raw results: {JSON_PATH.relative_to(ROOT)}")
    qdrant.close()


if __name__ == "__main__":
    main()