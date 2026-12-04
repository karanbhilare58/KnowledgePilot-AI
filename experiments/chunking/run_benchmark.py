"""Compare chunk-size configurations on a small, labeled project corpus.

Run from the repository root:
    ./.venv/bin/python -m experiments.chunking.run_benchmark

The retrieval metric uses a small BM25 implementation as a lexical baseline.
It is not an embedding or semantic-retrieval evaluation. A query is counted as
retrieved only when a ranked chunk fully contains its manually labeled evidence
span. This makes the benchmark deterministic and reproducible.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

from backend.ingestion.chunking import RegexTokenizer, chunk_document
from backend.ingestion.chunking.schema import Chunk
from backend.ingestion.normalization import normalize_document
from backend.ingestion.schema import Document

CONFIG_PATH = ROOT / "experiments/chunking/benchmark_config.json"
REPORT_PATH = ROOT / "experiments/chunking/results.md"
JSON_PATH = ROOT / "experiments/chunking/results.json"
CONFIGURATIONS = ((200, 30), (400, 60), (700, 100))
TOP_K = 5
TOKENIZER = RegexTokenizer()


def load_benchmark_config() -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if not config.get("documents") or not config.get("queries"):
        raise ValueError("Benchmark config must define documents and queries")
    return config


def load_documents(relative_paths: list[str]) -> dict[str, Document]:
    documents: dict[str, Document] = {}
    for relative_path in relative_paths:
        path = ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Benchmark source not found: {relative_path}")

        raw_content = path.read_text(encoding="utf-8")
        source = path.relative_to(ROOT).as_posix()
        document = Document(
            filename=path.name,
            file_type=path.suffix.lstrip(".").lower() or "text",
            content=raw_content,
            metadata={"source_path": source},
        )
        normalized = normalize_document(document)
        documents[source] = normalized

    return documents


def build_chunks(
    documents: dict[str, Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    return [
        chunk
        for document in documents.values()
        for chunk in chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            tokenizer=TOKENIZER,
        )
    ]


def bm25_scores(query: str, chunks: list[Chunk]) -> list[float]:
    """Return BM25 scores using regex-tokenized, case-folded terms."""

    tokenized_chunks = [
        [token.text.casefold() for token in TOKENIZER.tokenize(chunk.content)]
        for chunk in chunks
    ]
    query_terms = [
        token.text.casefold() for token in TOKENIZER.tokenize(query)
    ]
    if not chunks:
        return []

    document_frequency: Counter[str] = Counter()
    term_frequencies = [Counter(tokens) for tokens in tokenized_chunks]
    for tokens in tokenized_chunks:
        document_frequency.update(set(tokens))

    total_documents = len(chunks)
    average_length = sum(map(len, tokenized_chunks)) / total_documents
    k1 = 1.5
    b = 0.75
    scores: list[float] = []

    for tokens, frequencies in zip(tokenized_chunks, term_frequencies):
        document_length = len(tokens)
        score = 0.0
        for term in query_terms:
            frequency = frequencies[term]
            if frequency == 0:
                continue
            df = document_frequency[term]
            inverse_document_frequency = math.log(
                1 + (total_documents - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + k1 * (
                1 - b + b * document_length / average_length
            )
            score += inverse_document_frequency * (
                frequency * (k1 + 1) / denominator
            )
        scores.append(score)

    return scores


def ranked_indices(scores: list[float], chunks: list[Chunk]) -> list[int]:
    return sorted(
        range(len(chunks)),
        key=lambda index: (
            -scores[index],
            str(chunks[index].metadata.get("source_path", "")),
            chunks[index].chunk_index,
        ),
    )


def evaluate_queries(
    documents: dict[str, Document],
    chunks: list[Chunk],
    queries: list[dict[str, str]],
) -> dict[str, Any]:
    reciprocal_ranks: list[float] = []
    hit_counts = {1: 0, 3: 0, 5: 0}
    query_results: list[dict[str, Any]] = []

    for query in queries:
        source = query["source"]
        document = documents[source]
        evidence_start = document.content.find(query["evidence"])
        if evidence_start < 0:
            raise ValueError(
                f"Evidence string not found in {source}: {query['evidence']!r}"
            )
        evidence_end = evidence_start + len(query["evidence"])

        query_scores = bm25_scores(query["query"], chunks)
        ranking = ranked_indices(query_scores, chunks)
        relevant_rank: int | None = None
        top_results: list[dict[str, Any]] = []

        for rank, chunk_index in enumerate(ranking[:TOP_K], start=1):
            chunk = chunks[chunk_index]
            contains_evidence = (
                chunk.metadata.get("source_path") == source
                and chunk.start_char <= evidence_start
                and chunk.end_char >= evidence_end
            )
            top_results.append(
                {
                    "rank": rank,
                    "source": chunk.metadata.get("source_path"),
                    "chunk_index": chunk.chunk_index,
                    "score": round(query_scores[chunk_index], 4),
                    "contains_gold_evidence": contains_evidence,
                }
            )
            if contains_evidence and relevant_rank is None:
                relevant_rank = rank

        reciprocal_ranks.append(
            1.0 / relevant_rank if relevant_rank is not None else 0.0
        )
        for cutoff in hit_counts:
            if relevant_rank is not None and relevant_rank <= cutoff:
                hit_counts[cutoff] += 1

        query_results.append(
            {
                "query": query["query"],
                "gold_source": source,
                "relevant_rank": relevant_rank,
                "top_results": top_results,
            }
        )

    query_count = len(queries)
    return {
        "query_count": query_count,
        "hit_at_1": hit_counts[1] / query_count,
        "hit_at_3": hit_counts[3] / query_count,
        "hit_at_5": hit_counts[5] / query_count,
        "mrr_at_5": sum(reciprocal_ranks) / query_count,
        "queries": query_results,
    }


def summarize_configuration(
    documents: dict[str, Document],
    chunks: list[Chunk],
    queries: list[dict[str, str]],
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    source_unit_count = sum(
        len(TOKENIZER.tokenize(document.content))
        for document in documents.values()
    )
    chunk_unit_counts = [chunk.token_count for chunk in chunks]
    chunked_unit_count = sum(chunk_unit_counts)
    duplicated_units = chunked_unit_count - source_unit_count

    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "source_document_count": len(documents),
        "source_token_units": source_unit_count,
        "chunk_count": len(chunks),
        "average_chunk_units": statistics.mean(chunk_unit_counts)
        if chunk_unit_counts
        else 0,
        "median_chunk_units": statistics.median(chunk_unit_counts)
        if chunk_unit_counts
        else 0,
        "min_chunk_units": min(chunk_unit_counts) if chunk_unit_counts else 0,
        "max_chunk_units": max(chunk_unit_counts) if chunk_unit_counts else 0,
        "duplicated_token_units": duplicated_units,
        "duplication_overhead_pct": (
            duplicated_units / source_unit_count * 100
            if source_unit_count
            else 0
        ),
        "retrieval": evaluate_queries(documents, chunks, queries),
    }


def render_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Chunking experiment 01 — size and overlap comparison",
        "",
        "## Method",
        "",
        "- Corpus: five implementation files plus one fixed, long technical-guide fixture.",
        "- Tokenizer: `regex_word_punctuation_v1` (lexical units, not model tokens).",
        "- Chunk settings: 200/30, 400/60, and 700/100 (size/overlap).",
        "- Retrieval: BM25 lexical baseline over chunks; top-5 ranking.",
        "- Relevance: a result is relevant only when it fully contains the manually labeled evidence span.",
        "- Query set: nine natural-language questions with fixed source evidence labels.",
        "- This is a small pipeline sanity-check, not a generalizable RAG benchmark.",
        "",
        "## Results",
        "",
        "| Size / overlap | Chunks | Avg units | Median | Duplication overhead | Hit@1 | Hit@3 | Hit@5 | MRR@5 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for result in results:
        retrieval = result["retrieval"]
        lines.append(
            "| {size}/{overlap} | {count} | {average:.1f} | {median:.1f} | "
            "{duplication:.1f}% | {hit1:.3f} | {hit3:.3f} | {hit5:.3f} | {mrr:.3f} |".format(
                size=result["chunk_size"],
                overlap=result["chunk_overlap"],
                count=result["chunk_count"],
                average=result["average_chunk_units"],
                median=result["median_chunk_units"],
                duplication=result["duplication_overhead_pct"],
                hit1=retrieval["hit_at_1"],
                hit3=retrieval["hit_at_3"],
                hit5=retrieval["hit_at_5"],
                mrr=retrieval["mrr_at_5"],
            )
        )

    lines.extend(["", "## Query-level evidence retrieval", ""])
    for result in results:
        lines.extend(
            [
                f"### {result['chunk_size']} units / {result['chunk_overlap']} overlap",
                "",
            ]
        )
        for query_result in result["retrieval"]["queries"]:
            rank = query_result["relevant_rank"]
            rank_text = f"rank {rank}" if rank is not None else "not in top 5"
            lines.append(f"- **{query_result['query']}** — {rank_text}")
        lines.append("")

    lines.extend(
        [
            "## Interpretation limits",
            "",
            "The scores depend on this repository's small corpus, manually selected evidence strings, and lexical BM25 ranking. A higher score here does not establish better semantic retrieval or answer quality. The strict evidence-containment rule also penalizes chunks that contain only part of a labeled passage. Repeat the experiment on representative user documents and later with the exact embedding tokenizer and retrieval stack before choosing production settings.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    config = load_benchmark_config()
    documents = load_documents(config["documents"])
    results = []

    for chunk_size, overlap in CONFIGURATIONS:
        chunks = build_chunks(documents, chunk_size, overlap)
        results.append(
            summarize_configuration(
                documents,
                chunks,
                config["queries"],
                chunk_size,
                overlap,
            )
        )

    REPORT_PATH.write_text(render_report(results), encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(render_report(results))
    print(f"\nSaved report: {REPORT_PATH.relative_to(ROOT)}")
    print(f"Saved raw results: {JSON_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()