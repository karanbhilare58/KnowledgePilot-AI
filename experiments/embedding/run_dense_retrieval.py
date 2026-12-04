"""Run a BGE embedding + Qdrant retrieval smoke benchmark.

From the repository root:
    python -m experiments.embedding.run_dense_retrieval

By default this uses Qdrant's in-memory mode. Set QDRANT_URL to use a running
Qdrant server instead. The embedding model is downloaded from Hugging Face on
first use and cached outside the repository.
"""

from __future__ import annotations

import json
import os
import statistics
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
from backend.vectorstore import QdrantVectorStore
from experiments.chunking.run_benchmark import load_benchmark_config, load_documents

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "experiments/embedding/results.md"
JSON_PATH = ROOT / "experiments/embedding/results.json"
COLLECTION_NAME = "knowledgepilot_task3_demo"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 5
BATCH_SIZE = 16


def evaluate_dense_retrieval(
    encoder: SentenceTransformerEncoder,
    vector_store: QdrantVectorStore,
    documents: dict[str, Any],
    queries: list[dict[str, str]],
) -> dict[str, Any]:
    reciprocal_ranks: list[float] = []
    hit_counts = {1: 0, 3: 0, 5: 0}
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

        query_vector = encoder.embed_queries([item["query"]])[0]
        points = vector_store.search(query_vector, limit=TOP_K)
        relevant_rank: int | None = None
        top_results: list[dict[str, Any]] = []

        for rank, point in enumerate(points, start=1):
            payload = point.payload or {}
            metadata = payload.get("metadata") or {}
            contains_evidence = (
                metadata.get("source_path") == source
                and payload.get("start_char", -1) <= evidence_start
                and payload.get("end_char", -1) >= evidence_end
            )
            top_results.append(
                {
                    "rank": rank,
                    "source": metadata.get("source_path"),
                    "chunk_index": payload.get("chunk_index"),
                    "score": round(float(point.score), 5),
                    "contains_gold_evidence": contains_evidence,
                }
            )
            if contains_evidence and relevant_rank is None:
                relevant_rank = rank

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
                "top_results": top_results,
            }
        )

    count = len(queries)
    return {
        "query_count": count,
        "hit_at_1": hit_counts[1] / count,
        "hit_at_3": hit_counts[3] / count,
        "hit_at_5": hit_counts[5] / count,
        "mrr_at_5": sum(reciprocal_ranks) / count,
        "queries": query_results,
    }


def build_report(result: dict[str, Any]) -> str:
    metrics = result["retrieval"]
    lines = [
        "# Embedding experiment 01 — BGE + Qdrant dense retrieval",
        "",
        "## Configuration",
        "",
        f"- Model: `{result['model_name']}`",
        f"- Embedding dimension: {result['embedding_dimension']}",
        f"- Model maximum sequence length: {result['max_sequence_length']} tokens",
        f"- Query instruction: `{result['query_instruction']}`",
        f"- Chunk size / overlap: {result['chunk_size']} / {result['chunk_overlap']} model-token spans",
        f"- Qdrant mode: {result['qdrant_mode']}",
        f"- Indexed chunks: {result['chunk_count']}",
        (
            f"- Actual model-token count per chunk: mean {result['mean_chunk_tokens']:.1f}, "
            f"max {result['max_chunk_tokens']}"
        ),
        "",
        "## Retrieval results",
        "",
        "| Queries | Hit@1 | Hit@3 | Hit@5 | MRR@5 |",
        "|---:|---:|---:|---:|---:|",
        (
            f"| {metrics['query_count']} | {metrics['hit_at_1']:.3f} | "
            f"{metrics['hit_at_3']:.3f} | {metrics['hit_at_5']:.3f} | "
            f"{metrics['mrr_at_5']:.3f} |"
        ),
        "",
        "## Query-level evidence retrieval",
        "",
    ]

    for query in metrics["queries"]:
        rank = query["relevant_rank"]
        lines.append(
            f"- **{query['query']}** — "
            f"{'rank ' + str(rank) if rank is not None else 'not in top 5'}"
        )

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "This is a small, manually labeled smoke benchmark on a fixed six-document corpus. It validates the model-tokenizer → chunker → embedding → Qdrant → search path. It is not a representative production retrieval benchmark, and the result should not be compared directly with the earlier BM25 run as though the corpora and ranking mechanisms were identical. Evaluate on real technical manuals and a larger held-out query set before tuning chunk size, query instructions, or relevance thresholds.",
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

    # Assert every chunk fits the exact model limit, including special tokens.
    model_token_counts = [
        encoder.count_model_tokens(chunk.content, include_special_tokens=True)
        for chunk in chunks
    ]
    if any(count > encoder.max_sequence_length for count in model_token_counts):
        raise RuntimeError("At least one chunk exceeds the model sequence length")

    qdrant_url = os.getenv("QDRANT_URL")
    if qdrant_url:
        client = QdrantClient(url=qdrant_url)
        qdrant_mode = f"server ({qdrant_url})"
    else:
        client = QdrantClient(":memory:")
        qdrant_mode = "in-memory (ephemeral)"

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        vector_size=encoder.dimension,
    )
    for document in documents.values():
        vector_store.delete_by_document_id(document.document_id)

    submitted = embed_and_upsert_chunks(
        chunks,
        encoder,
        vector_store,
        batch_size=BATCH_SIZE,
    )
    retrieval = evaluate_dense_retrieval(
        encoder,
        vector_store,
        documents,
        config["queries"],
    )

    result = {
        "model_name": encoder.model_name,
        "embedding_dimension": encoder.dimension,
        "max_sequence_length": encoder.max_sequence_length,
        "query_instruction": encoder.query_instruction,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunk_count": submitted,
        "mean_chunk_tokens": statistics.mean(model_token_counts)
        if model_token_counts
        else 0,
        "max_chunk_tokens": max(model_token_counts) if model_token_counts else 0,
        "qdrant_mode": qdrant_mode,
        "retrieval": retrieval,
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
    client.close()


if __name__ == "__main__":
    main()