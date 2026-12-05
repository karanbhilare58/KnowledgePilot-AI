"""Evaluate dense, BM25, and hybrid retrieval on the versioned query set.

Run from the repository root:
    .venv/bin/python -m experiments.retrieval.run_retrieval_evaluation

The benchmark loads real project source files, creates BGE-tokenized chunks,
and uses identical graded evidence labels for every retrieval method. It
reports relevance metrics over answerable questions and keeps unanswerable
questions separate because answer generation/abstention is not implemented.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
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
from backend.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalRequest,
)
from backend.retrieval.hybrid import RetrievalComponent
from backend.vectorstore import QdrantVectorStore
from experiments.chunking.run_benchmark import load_documents
from experiments.retrieval.evaluation_metrics import (
    GoldEvidenceSpan,
    evaluate_ranked_hits,
    evaluate_threshold_policy,
    summarize_score_thresholds,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "experiments/retrieval/evaluation_dataset_v2.json"
REPORT_PATH = ROOT / "experiments/retrieval/evaluation_v2_results.md"
JSON_PATH = ROOT / "experiments/retrieval/evaluation_v2_results.json"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 10
CANDIDATE_K = 10
BATCH_SIZE = 16
WARMUP_ROUNDS = 1
MEASURED_ROUNDS = 3
RRF_K = 60
CUTOFFS = (1, 3, 5, 10)
AGGREGATE_METRICS = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "hit_at_10",
    "precision_at_5",
    "recall_at_5",
    "recall_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
    "mrr",
)


def load_evaluation_dataset(
    dataset_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    """Load and validate the versioned evidence-span dataset."""

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if dataset.get("version") not in {"2.1.0", "3.0.0"}:
        raise ValueError("Supported retrieval evaluation dataset versions: 2.1.0, 3.0.0")
    if not dataset.get("documents") or not dataset.get("queries"):
        raise ValueError("Evaluation dataset must include documents and queries")

    seen_ids: set[str] = set()
    for item in dataset["queries"]:
        query_id = item.get("id")
        if not query_id or query_id in seen_ids:
            raise ValueError(f"Missing or duplicate query ID: {query_id!r}")
        seen_ids.add(query_id)
        if not item.get("query", "").strip():
            raise ValueError(f"Empty query text in {query_id}")
        split = item.get("split", "development")
        if split not in {"development", "calibration", "test"}:
            raise ValueError(f"Invalid evaluation split for {query_id}: {split}")
        if dataset["version"] == "3.0.0" and "split" not in item:
            raise ValueError(f"Dataset v3 query {query_id} must declare a split")
        evidence = item.get("relevant_evidence", [])
        if item.get("answerable") and not evidence:
            raise ValueError(f"Answerable query {query_id} has no evidence labels")
        if not item.get("answerable") and evidence:
            raise ValueError(f"Unanswerable query {query_id} must not have evidence labels")
        if not item.get("answerable") and not item.get("unanswerable_reason", "").strip():
            raise ValueError(
                f"Unanswerable query {query_id} must state why it is unanswerable"
            )
        for label in evidence:
            if label.get("grade") not in (1, 2, 3):
                raise ValueError(f"Invalid relevance grade in {query_id}")
            if label.get("source") not in dataset["documents"]:
                raise ValueError(f"Unknown evidence source in {query_id}: {label.get('source')}")

    if dataset["version"] == "3.0.0":
        metadata = dataset.get("document_metadata", {})
        external_docs = set(dataset["documents"]) - {
            path
            for path in dataset["documents"]
            if not path.startswith("experiments/retrieval/corpus/external/")
        }
        if external_docs != set(metadata):
            raise ValueError("Dataset v3 source metadata must cover every external document")
        for split in ("calibration", "test"):
            selected = [item for item in dataset["queries"] if item["split"] == split]
            if not any(item["answerable"] for item in selected) or not any(
                not item["answerable"] for item in selected
            ):
                raise ValueError(
                    f"Dataset v3 {split} split must contain answerable and unanswerable queries"
                )

    return dataset


def resolve_evidence_labels(
    dataset: dict[str, Any],
    documents: dict[str, Any],
) -> dict[str, list[GoldEvidenceSpan]]:
    """Convert exact gold strings to normalized-document character offsets."""

    resolved: dict[str, list[GoldEvidenceSpan]] = {}
    for item in dataset["queries"]:
        spans: list[GoldEvidenceSpan] = []
        for label in item.get("relevant_evidence", []):
            source = label["source"]
            evidence_text = label["evidence"]
            content = documents[source].content
            start = content.find(evidence_text)
            if start < 0:
                raise ValueError(
                    f"Gold evidence not found after normalization: "
                    f"{item['id']} in {source}: {evidence_text!r}"
                )
            if content.find(evidence_text, start + 1) >= 0:
                raise ValueError(
                    f"Gold evidence is ambiguous (appears more than once): "
                    f"{item['id']} in {source}"
                )
            spans.append(
                GoldEvidenceSpan(
                    source=source,
                    start_char=start,
                    end_char=start + len(evidence_text),
                    grade=int(label["grade"]),
                )
            )
        resolved[item["id"]] = spans
    return resolved


def summarize_latency(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered) + 0.999999) - 1))
    return {
        "mean_ms": statistics.mean(samples) if samples else 0.0,
        "median_ms": statistics.median(samples) if samples else 0.0,
        "p95_ms": ordered[p95_index] if ordered else 0.0,
        "samples": len(samples),
    }


def validate_chunk_label_separation(
    queries: list[dict[str, Any]],
    evidence_by_query: dict[str, list[GoldEvidenceSpan]],
    chunks: list[Any],
) -> None:
    """Ensure separate gold items for one query map to distinct chunk units.

    Otherwise multiple sentence labels inside one chunk could be counted as
    separate ideal ranking results and distort nDCG. Merge such labels into
    one passage-level evidence span in the dataset.
    """

    for query in queries:
        candidate_chunk_sets: list[set[str]] = []
        for evidence in evidence_by_query[query["id"]]:
            candidate_ids = {
                chunk.chunk_id
                for chunk in chunks
                if chunk.metadata.get("source_path") == evidence.source
                and chunk.start_char <= evidence.start_char
                and chunk.end_char >= evidence.end_char
            }
            if not candidate_ids:
                raise ValueError(
                    f"Gold evidence is not fully contained in any chunk: "
                    f"{query['id']} ({evidence.source}:{evidence.start_char}-"
                    f"{evidence.end_char}). Adjust chunking or the evidence label."
                )
            candidate_chunk_sets.append(candidate_ids)

        for left_index, left_ids in enumerate(candidate_chunk_sets):
            for right_ids in candidate_chunk_sets[left_index + 1 :]:
                if left_ids.intersection(right_ids):
                    raise ValueError(
                        f"Multiple gold evidence labels for {query['id']} can be "
                        "satisfied by the same chunk. Merge them into one "
                        "passage-level label to keep nDCG well-defined."
                    )


def aggregate_answerable(
    query_results: list[dict[str, Any]],
) -> dict[str, float]:
    answerable = [item for item in query_results if item["answerable"]]
    if not answerable:
        return {metric: 0.0 for metric in AGGREGATE_METRICS}
    return {
        metric: statistics.mean(item["metrics"][metric] for item in answerable)
        for metric in AGGREGATE_METRICS
    }


def aggregate_by_query_type(
    query_results: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in query_results:
        if item["answerable"]:
            grouped[item["query_type"]].append(item)
    return {
        query_type: aggregate_answerable(items)
        for query_type, items in sorted(grouped.items())
    }


def evaluate_method(
    retriever: RetrievalComponent,
    queries: list[dict[str, Any]],
    evidence_by_query: dict[str, list[GoldEvidenceSpan]],
) -> dict[str, Any]:
    """Warm the model, evaluate relevance, and record repeated query latency."""

    prepared = [
        RetrievalRequest(query=item["query"], top_k=TOP_K) for item in queries
    ]

    for _ in range(WARMUP_ROUNDS):
        for request in prepared:
            retriever.retrieve(request)

    latency_samples: list[float] = []
    query_results: list[dict[str, Any]] = []
    unanswerable_returned: list[int] = []

    for item, request in zip(queries, prepared):
        response = None
        per_query_latencies: list[float] = []
        for _ in range(MEASURED_ROUNDS):
            started = time.perf_counter()
            response = retriever.retrieve(request)
            elapsed = (time.perf_counter() - started) * 1_000
            per_query_latencies.append(elapsed)
            latency_samples.append(elapsed)

        if response is None:  # Defensive; MEASURED_ROUNDS is positive.
            raise RuntimeError("Evaluation did not execute a retrieval request")

        metrics = evaluate_ranked_hits(
            response.results,
            evidence_by_query[item["id"]],
            cutoffs=CUTOFFS,
        )
        if not item["answerable"]:
            unanswerable_returned.append(response.result_count)

        query_results.append(
            {
                "id": item["id"],
                "query": item["query"],
                "query_type": item["query_type"],
                "answerable": item["answerable"],
                "split": item.get("split", "development"),
                "gold_evidence_count": metrics["gold_evidence_count"],
                "returned_count": response.result_count,
                "metrics": {
                    key: value
                    for key, value in metrics.items()
                    if key != "gold_evidence_count" and key != "retrieved_count"
                },
                "mean_latency_ms": statistics.mean(per_query_latencies),
                "top_results": [
                    {
                        "rank": hit.rank,
                        "source": hit.metadata.get("source_path"),
                        "chunk_index": hit.chunk_index,
                        "score": round(hit.score, 6),
                        "score_type": hit.score_type,
                    }
                    for hit in response.results
                ],
            }
        )

    answerable_count = sum(item["answerable"] for item in queries)
    unanswerable_count = len(queries) - answerable_count
    result = {
        "answerable_query_count": answerable_count,
        "unanswerable_query_count": unanswerable_count,
        "quality": aggregate_answerable(query_results),
        "by_query_type": aggregate_by_query_type(query_results),
        "latency": summarize_latency(latency_samples),
        "unanswerable_diagnostic": {
            "queries_with_candidates": sum(count > 0 for count in unanswerable_returned),
            "query_count": unanswerable_count,
            "mean_returned_candidates": (
                statistics.mean(unanswerable_returned)
                if unanswerable_returned
                else 0.0
            ),
        },
        "queries": query_results,
    }

    calibration_queries = [
        item for item in query_results if item["split"] == "calibration"
    ]
    test_queries = [item for item in query_results if item["split"] == "test"]
    development_queries = [
        item for item in query_results if item["split"] == "development"
    ]

    if calibration_queries and test_queries:
        calibration_diagnostic = summarize_score_thresholds(calibration_queries)
        calibration_threshold = calibration_diagnostic["best_in_sample_threshold"]
        calibrated_score_type = calibration_diagnostic["score_type"]
        if calibration_threshold is None or calibrated_score_type is None:
            raise ValueError(
                "Cannot calibrate an evidence threshold without a single score type "
                "and at least one retrieval score"
            )
        result["calibration"] = {
            "query_count": len(calibration_queries),
            "score_threshold_diagnostic": calibration_diagnostic,
        }
        result["held_out_test"] = evaluate_threshold_policy(
            test_queries,
            threshold=float(calibration_threshold),
            score_type=calibrated_score_type,
        )
        if development_queries:
            result["development_score_threshold_diagnostic"] = (
                summarize_score_thresholds(development_queries)
            )
    else:
        # Version 2 has no train/calibration/test split; retain its exploratory
        # all-query diagnostic for historical comparison only.
        result["score_threshold_diagnostic"] = summarize_score_thresholds(
            query_results
        )

    return result


def build_report(result: dict[str, Any]) -> str:
    def format_score_range(summary: dict[str, Any]) -> str:
        if not summary["count"]:
            return "n/a"
        return (
            f"{summary['min']:.5f} / {summary['median']:.5f} / "
            f"{summary['max']:.5f}"
        )

    def format_threshold(value: float | None) -> str:
        return f"{value:.6f}" if value is not None else "n/a"

    lines = [
        f"# Retrieval evaluation — dataset {result['dataset_version']}",
        "",
        "## Dataset and configuration",
        "",
        f"- Dataset version: `{result['dataset_version']}`",
        f"- Source documents: {result['document_count']}",
        f"- Chunks: {result['chunk_count']}",
        f"- Total questions: {result['query_count']}",
        f"- Answerable / unanswerable: {result['answerable_query_count']} / {result['unanswerable_query_count']}",
        f"- Gold evidence spans: {result['gold_evidence_count']}",
        f"- Embedding model/device: `{result['embedding_model']}` / `{result['device']}`",
        f"- Chunk size / overlap: {result['chunk_size']} / {result['chunk_overlap']} model-token spans",
        f"- Final top-K: {TOP_K}; hybrid candidate-K: {CANDIDATE_K}",
        f"- Warm-up / measured repetitions: {WARMUP_ROUNDS} / {MEASURED_ROUNDS}",
        "- Relevance metrics are macro-averaged over answerable queries only.",
        "",
        "## Retrieval quality and latency",
        "",
        "| Method | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Recall@10 | Precision@5 | nDCG@5 | nDCG@10 | MRR@10 | Mean ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("dense", "bm25", "hybrid_rrf"):
        item = result["methods"][method]
        quality = item["quality"]
        latency = item["latency"]
        lines.append(
            f"| {method} | {quality['hit_at_1']:.3f} | {quality['hit_at_3']:.3f} | "
            f"{quality['hit_at_5']:.3f} | {quality['recall_at_5']:.3f} | "
            f"{quality['recall_at_10']:.3f} | {quality['precision_at_5']:.3f} | "
            f"{quality['ndcg_at_5']:.3f} | {quality['ndcg_at_10']:.3f} | "
            f"{quality['mrr']:.3f} | {latency['mean_ms']:.2f} | {latency['p95_ms']:.2f} |"
        )

    if result.get("split_summary"):
        lines.extend(
            [
                "",
                "## Evaluation splits",
                "",
                "| Split | Total | Answerable | Unanswerable |",
                "|---|---:|---:|---:|",
            ]
        )
        for split, counts in result["split_summary"].items():
            lines.append(
                f"| {split} | {counts['total']} | {counts['answerable']} | "
                f"{counts['unanswerable']} |"
            )

    lines.extend(["", "## Query-type breakdown", ""])
    for method in ("dense", "bm25", "hybrid_rrf"):
        lines.extend([f"### {method}", ""])
        lines.append("| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |")
        lines.append("|---|---:|---:|---:|---:|")
        for query_type, metrics in result["methods"][method]["by_query_type"].items():
            count = sum(
                1
                for query in result["methods"][method]["queries"]
                if query["answerable"] and query["query_type"] == query_type
            )
            lines.append(
                f"| {query_type} | {count} | {metrics['recall_at_10']:.3f} | "
                f"{metrics['ndcg_at_10']:.3f} | {metrics['mrr']:.3f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Unanswerable-query diagnostic",
            "",
            "| Method | Unanswerable queries | Queries returning candidates | Mean candidates returned |",
            "|---|---:|---:|---:|",
        ]
    )
    for method in ("dense", "bm25", "hybrid_rrf"):
        item = result["methods"][method]["unanswerable_diagnostic"]
        lines.append(
            f"| {method} | {item['query_count']} | {item['queries_with_candidates']} | "
            f"{item['mean_returned_candidates']:.2f} |"
        )

    lines.extend(
        [
            "",
            "Returned candidates are not automatically evidence that an answer exists. A retriever ranks the closest available passages even for questions the corpus cannot answer.",
            "",
        ]
    )

    if all("calibration" in result["methods"][method] for method in ("dense", "bm25", "hybrid_rrf")):
        lines.extend(
            [
                "## Calibrated cutoffs and held-out answerability test",
                "",
                "For each method, the top-score cutoff was selected using only the calibration queries. That fixed cutoff was then applied unchanged to the separate test queries. No threshold was re-optimized on the test split. Cosine, BM25, and RRF scores use separate cutoffs because their scales are not comparable.",
                "",
                "| Method | Score type | Calibration cutoff | Calibration balanced accuracy | Test balanced accuracy | Test answerable accepted | Test unanswerable rejected | Test false acceptance |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for method in ("dense", "bm25", "hybrid_rrf"):
            calibration = result["methods"][method]["calibration"][
                "score_threshold_diagnostic"
            ]
            held_out = result["methods"][method]["held_out_test"]
            lines.append(
                f"| {method} | {calibration['score_type'] or 'n/a'} | "
                f"{format_threshold(calibration['best_in_sample_threshold'])} | "
                f"{calibration['best_in_sample_balanced_accuracy']:.3f} | "
                f"{held_out['balanced_accuracy']:.3f} | "
                f"{held_out['answerable_acceptance']:.1%} | "
                f"{held_out['unanswerable_rejection']:.1%} | "
                f"{held_out['false_acceptance_rate']:.1%} |"
            )
        lines.extend(
            [
                "",
                "The calibration and test prompts are disjoint, but both splits query the same combined corpus. This is query-level holdout, not document-level holdout. The labels are model-authored provisional qrels and still require independent human review. Treat the result as an initial external-source check, not production calibration.",
                "",
                "The runtime EvidenceSufficiencyGate still has no default threshold. Configure a per-score-type cutoff only after human review and a substantially larger representative test. A score passing the gate is not proof that a passage entails an answer.",
            ]
        )
    else:
        lines.extend(
            [
                "## Top-score threshold diagnostic — exploratory only",
                "",
                "A minimum top-score cutoff is an inexpensive first-stage signal. The score scales are method-specific, and the best threshold below is selected and measured on the same sample; it is not a validated production operating point.",
                "",
                "| Method | Score type | Answerable min / median / max | Unanswerable min / median / max | Ranges overlap? | Best in-sample cutoff | Balanced accuracy | Answerable accepted | Unanswerable rejected |",
                "|---|---|---:|---:|:---:|---:|---:|---:|---:|",
            ]
        )
        for method in ("dense", "bm25", "hybrid_rrf"):
            diagnostic = result["methods"][method]["score_threshold_diagnostic"]
            lines.append(
                f"| {method} | {diagnostic['score_type'] or 'mixed/none'} | "
                f"{format_score_range(diagnostic['answerable_top_score'])} | "
                f"{format_score_range(diagnostic['unanswerable_top_score'])} | "
                f"{'yes' if diagnostic['ranges_overlap'] else 'no'} | "
                f"{format_threshold(diagnostic['best_in_sample_threshold'])} | "
                f"{diagnostic['best_in_sample_balanced_accuracy']:.3f} | "
                f"{diagnostic['best_in_sample_answerable_acceptance']:.1%} | "
                f"{diagnostic['best_in_sample_unanswerable_rejection']:.1%} |"
            )
        lines.append(
            "The runtime EvidenceSufficiencyGate therefore has no default thresholds and abstains with uncalibrated status."
        )

    source_count = result["document_count"]
    answerable_count = result["answerable_query_count"]
    unanswerable_count = result["unanswerable_query_count"]
    interpretation = (
        f"The evaluation uses {source_count} documents and {result['query_count']} manually authored questions, "
        f"with {answerable_count} answerable and {unanswerable_count} unanswerable labels. "
        "Unanswerable means not supported by the declared source corpus, not that the fact cannot exist elsewhere."
    )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            interpretation,
        ]
    )
    if result.get("source_manifest"):
        lines.append(
            "The original repository-only questions are retained as development data and excluded from threshold calibration and held-out testing. External qrels are model-authored provisional labels, not independent human judgments."
        )
    lines.extend(
        [
            "",
            "Latency is measured after model warm-up on a local CPU with in-memory Qdrant. It excludes model startup, remote database network latency, API serialization, concurrency, and queueing. These numbers must not be presented as a production SLO.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Versioned evaluation dataset JSON (default: dataset v2)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORT_PATH,
        help="Markdown report output path",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=JSON_PATH,
        help="Raw JSON result output path",
    )
    args = parser.parse_args(argv)

    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    report_path = args.report if args.report.is_absolute() else ROOT / args.report
    json_path = args.json if args.json.is_absolute() else ROOT / args.json

    dataset = load_evaluation_dataset(dataset_path)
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

    validate_chunk_label_separation(dataset["queries"], evidence_by_query, chunks)

    qdrant = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(
        client=qdrant,
        collection_name=f"knowledgepilot_evaluation_{dataset['version'].replace('.', '_')}",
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
        methods[name] = evaluate_method(
            retriever,
            dataset["queries"],
            evidence_by_query,
        )

    answerable_count = sum(item["answerable"] for item in dataset["queries"])
    split_summary: dict[str, dict[str, int]] = {}
    for split in ("development", "calibration", "test"):
        split_queries = [
            item
            for item in dataset["queries"]
            if item.get("split", "development") == split
        ]
        if split_queries:
            split_answerable = sum(item["answerable"] for item in split_queries)
            split_summary[split] = {
                "total": len(split_queries),
                "answerable": split_answerable,
                "unanswerable": len(split_queries) - split_answerable,
            }
    result = {
        "dataset_version": dataset["version"],
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "query_count": len(dataset["queries"]),
        "answerable_query_count": answerable_count,
        "unanswerable_query_count": len(dataset["queries"]) - answerable_count,
        "gold_evidence_count": sum(len(spans) for spans in evidence_by_query.values()),
        "embedding_model": encoder.model_name,
        "device": device,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "candidate_k": CANDIDATE_K,
        "top_k": TOP_K,
        "rrf_rank_constant": RRF_K,
        "warmup_rounds": WARMUP_ROUNDS,
        "measured_rounds": MEASURED_ROUNDS,
        "split_summary": split_summary,
        "source_manifest": dataset.get("external_corpus", {}).get(
            "source_manifest"
        ),
        "methods": methods,
    }
    report = build_report(result)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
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