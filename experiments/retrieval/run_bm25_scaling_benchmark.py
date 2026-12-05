"""Compare inverted-index BM25 lookup with a full-scan reference.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.run_bm25_scaling_benchmark

The full-scan implementation is retained only as an experiment reference. The
production BM25Index uses postings lists and top-k selection.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

from backend.ingestion.chunking.schema import Chunk
from backend.ingestion.chunking.tokenizer import RegexTokenizer
from backend.retrieval import BM25Index

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "experiments/retrieval/bm25_scaling_results.md"
JSON_PATH = ROOT / "experiments/retrieval/bm25_scaling_results.json"
CORPUS_SIZES = (1_000, 5_000, 15_000)
QUERY = "JWT refresh access token"
QUERY_TERMS = Counter(
    token.text.casefold()
    for token in RegexTokenizer().tokenize(QUERY)
    if any(character.isalnum() or character == "_" for character in token.text)
)
TOP_K = 5
WARMUP_ROUNDS = 3
MEASURED_ROUNDS = 30


def make_chunks(count: int) -> list[Chunk]:
    """Build deterministic synthetic chunks with sparse target-term overlap."""

    chunks: list[Chunk] = []
    for index in range(count):
        text = (
            f"Engineering reference section {index} describes API configuration "
            "database connections request handling and service operations."
        )
        if index % 100 == 0:
            text += " JWT refresh access token rotation and renewal procedure."
        chunks.append(
            Chunk(
                chunk_id=f"{index:064x}",
                document_id=f"document-{index}",
                chunk_index=0,
                filename=f"document-{index}.txt",
                file_type="txt",
                content=text,
                page_number=None,
                start_char=0,
                end_char=len(text),
                token_count=len(text.split()),
                tokenizer="synthetic-test",
                metadata={},
            )
        )
    return chunks


def full_scan_search(
    chunks: list[Chunk],
    frequencies: list[Counter[str]],
    lengths: list[int],
    document_frequency: Counter[str],
    average_length: float,
    query_terms: Counter[str],
    *,
    top_k: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[str]:
    """Reference BM25 search that visits every chunk for every query."""

    total_documents = len(chunks)
    scored: list[tuple[float, str]] = []

    for index, chunk in enumerate(chunks):
        score = 0.0
        for term, query_count in query_terms.items():
            term_frequency = frequencies[index][term]
            if not term_frequency:
                continue
            df = document_frequency[term]
            idf = math.log(1.0 + (total_documents - df + 0.5) / (df + 0.5))
            normalizer = k1 * (1.0 - b + b * lengths[index] / average_length)
            score += query_count * idf * (
                term_frequency * (k1 + 1.0) / (term_frequency + normalizer)
            )
        if score > 0.0:
            scored.append((score, chunk.chunk_id))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk_id for _, chunk_id in scored[:top_k]]


def measure(callable_: Any) -> list[float]:
    for _ in range(WARMUP_ROUNDS):
        callable_()
    samples: list[float] = []
    for _ in range(MEASURED_ROUNDS):
        started = time.perf_counter()
        callable_()
        samples.append((time.perf_counter() - started) * 1_000)
    return samples


def summarize(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[p95_index],
    }


def main() -> None:
    result: dict[str, Any] = {"query": QUERY, "top_k": TOP_K, "corpora": {}}
    for count in CORPUS_SIZES:
        chunks = make_chunks(count)
        started = time.perf_counter()
        index = BM25Index(chunks)
        index_build_ms = (time.perf_counter() - started) * 1_000

        # Precompute the same per-chunk term frequencies as the earlier
        # full-scan implementation so the comparison focuses on query work.
        frequencies = [Counter(index._tokenize(chunk.content)) for chunk in chunks]
        lengths = [sum(frequency.values()) for frequency in frequencies]
        document_frequency: Counter[str] = Counter()
        for frequency in frequencies:
            document_frequency.update(frequency.keys())
        average_length = statistics.mean(lengths) if lengths else 0.0

        full_scan_ids = full_scan_search(
            chunks,
            frequencies,
            lengths,
            document_frequency,
            average_length,
            QUERY_TERMS,
            top_k=TOP_K,
        )
        inverted_ids = [
            match.chunk.chunk_id for match in index.search(QUERY, top_k=TOP_K)
        ]
        if inverted_ids != full_scan_ids:
            raise AssertionError(
                f"BM25 result mismatch at corpus size {count}: "
                f"{inverted_ids} != {full_scan_ids}"
            )

        full_scan_latency = summarize(
            measure(
                partial(
                    full_scan_search,
                    chunks,
                    frequencies,
                    lengths,
                    document_frequency,
                    average_length,
                    QUERY_TERMS,
                    top_k=TOP_K,
                )
            )
        )
        inverted_latency = summarize(
            measure(partial(index.search, QUERY, top_k=TOP_K))
        )
        result["corpora"][str(count)] = {
            "index_build_ms": index_build_ms,
            "matching_chunks": len(index.search(QUERY, top_k=count)),
            "full_scan": full_scan_latency,
            "inverted_index": inverted_latency,
            "speedup_median": (
                full_scan_latency["median_ms"]
                / inverted_latency["median_ms"]
            ),
        }

    lines = [
        "# Retrieval experiment 05 — BM25 inverted-index scaling",
        "",
        f"- Query: `{QUERY}`",
        f"- Top-K: {TOP_K}",
        f"- Warmups: {WARMUP_ROUNDS}; measured calls: {MEASURED_ROUNDS}",
        "- The full-scan reference precomputes term frequencies exactly once, as the earlier BM25 implementation did.",
        "- Both methods are checked to return identical top-K chunk IDs before timing.",
        "",
        "| Chunks | Index build ms | Full scan mean ms | Inverted mean ms | Full scan median ms | Inverted median ms | Median speedup |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for count in CORPUS_SIZES:
        item = result["corpora"][str(count)]
        lines.append(
            f"| {count:,} | {item['index_build_ms']:.2f} | "
            f"{item['full_scan']['mean_ms']:.3f} | "
            f"{item['inverted_index']['mean_ms']:.3f} | "
            f"{item['full_scan']['median_ms']:.3f} | "
            f"{item['inverted_index']['median_ms']:.3f} | "
            f"{item['speedup_median']:.1f}x |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The full-scan method examines every chunk for each query. The inverted-index method visits only postings for the query terms, then selects top-K without sorting every matching document. The index has a one-time build cost and uses additional memory for its postings lists. Query results must remain identical; speed is not useful if ranking changes unexpectedly.",
            "",
            "These are synthetic, single-process measurements. Real corpora have different term distributions, document lengths, filters, and concurrency. Use them to validate the algorithmic change, not to predict deployed latency.",
            "",
        ]
    )
    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(report)
    print(f"\nSaved report: {REPORT_PATH.relative_to(ROOT)}")
    print(f"Saved raw results: {JSON_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()