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
import hashlib
import json
import os
import random
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from qdrant_client import QdrantClient

from backend.ingestion.chunking import chunk_document
from backend.ingestion.embedding import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
    embed_and_upsert_chunks,
)
from backend.ingestion.normalization import normalize_document
from backend.ingestion.schema import Document
from backend.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalRequest,
)
from backend.retrieval.hybrid import RetrievalComponent
from backend.vectorstore import QdrantVectorStore
from experiments.chunking.run_benchmark import load_documents as load_plain_documents
from experiments.evaluation.ragas.context_metrics import (
    CONTEXT_INPUT_SCHEMA_VERSION,
    build_context_retrieval_sample,
)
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
    if dataset.get("version") not in {"2.1.0", "3.0.0", "4.0.0"}:
        raise ValueError(
            "Supported retrieval evaluation dataset versions: 2.1.0, 3.0.0, 4.0.0"
        )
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
        if dataset["version"] in {"3.0.0", "4.0.0"} and "split" not in item:
            raise ValueError(f"Dataset {dataset['version']} query {query_id} must declare a split")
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

    if dataset["version"] in {"3.0.0", "4.0.0"}:
        metadata = dataset.get("document_metadata", {})
        external_docs = set(dataset["documents"]) - {
            path
            for path in dataset["documents"]
            if not path.startswith("experiments/retrieval/corpus/external/")
        }
        if external_docs != set(metadata):
            raise ValueError("Dataset v3 source metadata must cover every external document")

        external_corpus = dataset.get("external_corpus", {})
        if external_corpus.get("split_unit") != "source_document":
            raise ValueError("Dataset v3 must use source-document-level splits")
        declared_calibration_sources = set(
            external_corpus.get("calibration_source_documents", [])
        )
        declared_test_sources = set(external_corpus.get("test_source_documents", []))
        if not declared_calibration_sources or not declared_test_sources:
            raise ValueError("Dataset v3 must declare calibration and test source documents")
        if declared_calibration_sources & declared_test_sources:
            raise ValueError("Calibration and test source documents must be disjoint")
        if declared_calibration_sources | declared_test_sources != external_docs:
            raise ValueError("Every external document must belong to exactly one holdout split")

        observed_split_sources: dict[str, set[str]] = {
            "calibration": set(),
            "test": set(),
        }
        for item in dataset["queries"]:
            split = item["split"]
            if split == "development":
                continue
            scope_source = item.get("scope_source")
            if scope_source not in external_docs:
                raise ValueError(
                    f"External query {item['id']} must declare a valid scope_source"
                )
            observed_split_sources[split].add(scope_source)
            evidence_sources = {label["source"] for label in item["relevant_evidence"]}
            if item["answerable"] and evidence_sources != {scope_source}:
                raise ValueError(
                    f"Answerable query {item['id']} evidence must match its scope_source"
                )
            if not item["answerable"] and item["relevant_evidence"]:
                raise ValueError(
                    f"Unanswerable query {item['id']} cannot contain evidence labels"
                )

        for split in ("calibration", "test"):
            selected = [item for item in dataset["queries"] if item["split"] == split]
            if not any(item["answerable"] for item in selected) or not any(
                not item["answerable"] for item in selected
            ):
                raise ValueError(
                    f"Dataset v3 {split} split must contain answerable and unanswerable queries"
                )
        if observed_split_sources["calibration"] != declared_calibration_sources:
            raise ValueError("Calibration queries do not match declared calibration documents")
        if observed_split_sources["test"] != declared_test_sources:
            raise ValueError("Test queries do not match declared held-out documents")

        folds = external_corpus.get("folds", [])
        if len(folds) != 2:
            raise ValueError("Dataset v3 must define exactly two source-grouped holdout folds")
        fold_ids: set[str] = set()
        for fold in folds:
            fold_id = fold.get("fold_id")
            calibration_sources = set(fold.get("calibration_source_documents", []))
            test_sources = set(fold.get("test_source_documents", []))
            if not fold_id or fold_id in fold_ids:
                raise ValueError("Source holdout folds must have unique non-empty IDs")
            fold_ids.add(fold_id)
            if not calibration_sources or not test_sources:
                raise ValueError(f"Fold {fold_id} must have calibration and test sources")
            if calibration_sources & test_sources:
                raise ValueError(f"Fold {fold_id} calibration/test sources must be disjoint")
            if calibration_sources | test_sources != external_docs:
                raise ValueError(f"Fold {fold_id} must cover every external source document")
            for split_name, source_group in (
                ("calibration", calibration_sources),
                ("test", test_sources),
            ):
                selected = [
                    item for item in dataset["queries"]
                    if item.get("scope_source") in source_group
                ]
                if not any(item["answerable"] for item in selected) or not any(
                    not item["answerable"] for item in selected
                ):
                    raise ValueError(
                        f"Fold {fold_id} {split_name} must contain answerable and unanswerable queries"
                    )
        fold_a = folds[0]
        if (
            set(fold_a["calibration_source_documents"]) != declared_calibration_sources
            or set(fold_a["test_source_documents"]) != declared_test_sources
        ):
            raise ValueError("Dataset v3 base split labels must match Fold A assignments")
        for source in external_docs:
            held_out_count = sum(
                source in set(fold["test_source_documents"]) for fold in folds
            )
            if held_out_count != 1:
                raise ValueError(
                    f"External source {source} must be held out in exactly one fold"
                )

    return dataset


def load_documents(document_paths: list[str]) -> dict[str, Document]:
    """Load benchmark documents, extracting DocBook SGML into readable text.

    The PostgreSQL manual source is retained in its original SGML form. For
    retrieval only, block-level DocBook elements are extracted, inline markup
    is removed, and whitespace is normalized before chunking.
    """

    sgml_paths = [path for path in document_paths if Path(path).suffix.lower() == ".sgml"]
    plain_paths = [path for path in document_paths if path not in sgml_paths]
    documents = load_plain_documents(plain_paths)

    for relative_path in sgml_paths:
        path = ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Benchmark source not found: {relative_path}")
        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "xml")
        blocks: list[str] = []
        for node in soup.find_all(["title", "para", "programlisting", "synopsis"]):
            separator = "\n" if node.name in {"programlisting", "synopsis"} else " "
            content = node.get_text(separator=separator, strip=True)
            if node.name not in {"programlisting", "synopsis"}:
                content = re.sub(r"\s+", " ", content)
            else:
                content = "\n".join(line.rstrip() for line in content.splitlines()).strip()
            if content:
                blocks.append(content)
        extracted = "\n\n".join(blocks)
        source = path.relative_to(ROOT).as_posix()
        document = Document(
            filename=path.name,
            file_type="sgml",
            content=extracted,
            metadata={"source_path": source, "content_transform": "docbook_block_text_v1"},
        )
        documents[source] = normalize_document(document)

    return documents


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


def build_source_split_document_paths(
    document_paths: list[str],
    fold: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    """Build isolated calibration/test corpora for one source-grouped fold.

    External documents assigned to the opposite side are excluded from each
    index. Repository development documents are retained in both as background.
    """

    calibration_sources = set(fold.get("calibration_source_documents", []))
    test_sources = set(fold.get("test_source_documents", []))
    external_sources = calibration_sources | test_sources
    common_documents = set(document_paths) - external_sources
    calibration_documents = common_documents | calibration_sources
    test_documents = common_documents | test_sources

    if not calibration_sources or not test_sources:
        raise ValueError("Calibration and test source documents must both be configured")
    if calibration_sources & test_sources:
        raise ValueError("Calibration and test external documents must be disjoint")
    if external_sources - set(document_paths):
        raise ValueError("A declared holdout document is missing from the dataset")

    return (
        sorted(common_documents),
        sorted(calibration_documents),
        sorted(test_documents),
    )


def chunk_document_paths(
    documents: dict[str, Any],
    document_paths: list[str],
    encoder: SentenceTransformerEncoder,
) -> list[Any]:
    """Chunk a document subset with the exact benchmark tokenizer settings."""

    return [
        chunk
        for path in document_paths
        for chunk in chunk_document(
            documents[path],
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            tokenizer=encoder.tokenizer,
        )
    ]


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
    on_retrieval: Callable[[dict[str, Any], Any], None] | None = None,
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
                "scope_source": item.get("scope_source"),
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
        if on_retrieval is not None:
            on_retrieval(item, response)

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


def build_retriever_bundle(
    chunks: list[Any],
    encoder: SentenceTransformerEncoder,
    *,
    collection_name: str,
) -> tuple[QdrantClient, dict[str, RetrievalComponent]]:
    """Build dense, BM25, and Hybrid-RRF retrievers for one document subset."""

    client = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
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
    return client, {"dense": dense, "bm25": bm25, "hybrid_rrf": hybrid}


def evaluate_document_holdout_folds(
    dataset: dict[str, Any],
    documents: dict[str, Any],
    encoder: SentenceTransformerEncoder,
    evidence_by_query: dict[str, list[GoldEvidenceSpan]],
    context_metrics_inputs_jsonl: Path | None = None,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Run grouped source-document holdout without cross-index source leakage.

    Each fold builds two independent search indexes. Calibration queries are
    searched only against shared development sources plus calibration sources;
    held-out queries are searched only against shared development sources plus
    test sources. Thresholds are selected on calibration results and applied
    unchanged to that fold's test results.
    """

    external_corpus = dataset["external_corpus"]
    expected_test_ids = {
        item["id"]
        for item in dataset["queries"]
        if item.get("split") == "test"
    }
    expected_test_sources = set(external_corpus.get("test_source_documents", []))
    expected_test_id_list = sorted(expected_test_ids)
    context_exported_ids: set[str] = set()
    context_export_fold_id: str | None = None
    if context_metrics_inputs_jsonl is not None:
        if dataset_path is None:
            raise ValueError("dataset_path is required when exporting context metrics inputs")
        matching_folds = [
            fold
            for fold in external_corpus["folds"]
            if expected_test_sources.issubset(set(fold["test_source_documents"]))
        ]
        if len(matching_folds) != 1:
            raise ValueError(
                "Expected exactly one source-holdout fold for the untouched test split"
            )
        context_export_fold_id = matching_folds[0]["fold_id"]
        context_metrics_inputs_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if context_metrics_inputs_jsonl.exists():
            raise FileExistsError(
                "Context-metrics export already exists; choose a new path to avoid "
                f"mixing runs: {context_metrics_inputs_jsonl}"
            )
        context_header = {
            "record_type": "metadata",
            "schema_version": CONTEXT_INPUT_SCHEMA_VERSION,
            "metadata": {
                "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
                "dataset_version": dataset["version"],
                "split": "test",
                "fold_ids": [context_export_fold_id],
                "expected_test_query_ids": expected_test_id_list,
                "embedding_model": encoder.model_name,
                "retriever": "hybrid_rrf",
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "candidate_k": CANDIDATE_K,
                "top_k": TOP_K,
                "rrf_rank_constant": RRF_K,
            },
        }
        context_metrics_inputs_jsonl.write_text(
            json.dumps(context_header, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def export_test_retrieval(
        fold_id: str,
        query: dict[str, Any],
        retrieval: Any,
    ) -> None:
        if context_metrics_inputs_jsonl is None:
            return
        if query["id"] not in expected_test_ids:
            return
        sample = build_context_retrieval_sample(
            query_id=query["id"],
            fold_id=fold_id,
            retrieval=retrieval,
            max_passages=TOP_K,
        )
        with context_metrics_inputs_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"record_type": "sample", **sample.model_dump(mode="json")},
                    ensure_ascii=False,
                )
                + "\n"
            )
        context_exported_ids.add(query["id"])

    fold_results: dict[str, list[dict[str, Any]]] = {
        "dense": [],
        "bm25": [],
        "hybrid_rrf": [],
    }

    for fold in external_corpus["folds"]:
        fold_id = fold["fold_id"]
        common_paths, calibration_paths, test_paths = build_source_split_document_paths(
            dataset["documents"], fold
        )
        calibration_sources = set(fold["calibration_source_documents"])
        test_sources = set(fold["test_source_documents"])
        calibration_queries = [
            item
            for item in dataset["queries"]
            if item.get("scope_source") in calibration_sources
        ]
        test_queries = [
            item
            for item in dataset["queries"]
            if item.get("scope_source") in test_sources
        ]
        if context_metrics_inputs_jsonl is not None and fold_id == context_export_fold_id:
            actual_test_query_ids = {item["id"] for item in test_queries}
            if actual_test_query_ids != expected_test_ids:
                raise ValueError(
                    "The selected source-holdout fold does not exactly match the "
                    "untouched test split"
                )

        calibration_chunks = chunk_document_paths(documents, calibration_paths, encoder)
        test_chunks = chunk_document_paths(documents, test_paths, encoder)
        validate_chunk_label_separation(
            calibration_queries, evidence_by_query, calibration_chunks
        )
        validate_chunk_label_separation(test_queries, evidence_by_query, test_chunks)

        calibration_client, calibration_retrievers = build_retriever_bundle(
            calibration_chunks,
            encoder,
            collection_name=f"knowledgepilot_{fold_id}_calibration",
        )
        test_client, test_retrievers = build_retriever_bundle(
            test_chunks,
            encoder,
            collection_name=f"knowledgepilot_{fold_id}_test",
        )
        try:
            for method_name in ("dense", "bm25", "hybrid_rrf"):
                calibration_result = evaluate_method(
                    calibration_retrievers[method_name],
                    calibration_queries,
                    evidence_by_query,
                )
                on_retrieval = None
                if (
                    context_metrics_inputs_jsonl is not None
                    and method_name == "hybrid_rrf"
                    and fold_id == context_export_fold_id
                ):
                    on_retrieval = (
                        lambda query, response, export_fold_id=fold_id: export_test_retrieval(
                            export_fold_id,
                            query,
                            response,
                        )
                    )
                test_result = evaluate_method(
                    test_retrievers[method_name],
                    test_queries,
                    evidence_by_query,
                    on_retrieval=on_retrieval,
                )
                calibration_diagnostic = summarize_score_thresholds(
                    calibration_result["queries"]
                )
                threshold = calibration_diagnostic["best_in_sample_threshold"]
                score_type = calibration_diagnostic["score_type"]
                if threshold is None or score_type is None:
                    raise ValueError(
                        f"Fold {fold_id} cannot calibrate {method_name}: "
                        "no consistent retrieval score type or top score"
                    )
                held_out = evaluate_threshold_policy(
                    test_result["queries"],
                    threshold=float(threshold),
                    score_type=score_type,
                )
                held_out_queries = []
                for query_result in test_result["queries"]:
                    top_results = query_result["top_results"]
                    top_score = float(top_results[0]["score"]) if top_results else None
                    held_out_queries.append(
                        {
                            **query_result,
                            "gate_accepted": (
                                top_score is not None and top_score >= float(threshold)
                            ),
                            "gate_score": top_score,
                            "gate_threshold": float(threshold),
                        }
                    )
                fold_results[method_name].append(
                    {
                        "fold_id": fold_id,
                        "calibration_documents": sorted(calibration_sources),
                        "test_documents": sorted(test_sources),
                        "common_development_documents": common_paths,
                        "calibration_index_document_count": len(calibration_paths),
                        "test_index_document_count": len(test_paths),
                        "calibration_index_chunk_count": len(calibration_chunks),
                        "test_index_chunk_count": len(test_chunks),
                        "calibration_query_count": len(calibration_queries),
                        "test_query_count": len(test_queries),
                        "calibration": calibration_diagnostic,
                        "calibration_queries": [
                            {
                                "id": item["id"],
                                "scope_source": item.get("scope_source"),
                                "answerable": item["answerable"],
                                "top_score": (
                                    item["top_results"][0]["score"]
                                    if item["top_results"]
                                    else None
                                ),
                            }
                            for item in calibration_result["queries"]
                        ],
                        "held_out_test": held_out,
                        "held_out_query_ids": [item["id"] for item in test_queries],
                        "held_out_queries": held_out_queries,
                    }
                )
        finally:
            calibration_client.close()
            test_client.close()

    summary: dict[str, Any] = {}
    external_sources = set(external_corpus["calibration_source_documents"]) | set(
        external_corpus["test_source_documents"]
    )
    all_external_query_ids = {
        item["id"]
        for item in dataset["queries"]
        if item.get("scope_source") in external_sources
    }
    for method_name, folds in fold_results.items():
        observed_test_ids = [
            query_id
            for fold in folds
            for query_id in fold["held_out_query_ids"]
        ]
        if len(observed_test_ids) != len(set(observed_test_ids)):
            raise ValueError(f"{method_name} source holdout folds tested a query more than once")
        if set(observed_test_ids) != all_external_query_ids:
            raise ValueError(f"{method_name} source holdout folds did not test every external query")

        answerable_count = sum(
            fold["held_out_test"]["answerable_count"] for fold in folds
        )
        unanswerable_count = sum(
            fold["held_out_test"]["unanswerable_count"] for fold in folds
        )
        answerable_accepted = sum(
            fold["held_out_test"]["answerable_accepted"] for fold in folds
        )
        unanswerable_rejected = sum(
            fold["held_out_test"]["unanswerable_rejected"] for fold in folds
        )
        answerable_acceptance = (
            answerable_accepted / answerable_count if answerable_count else 0.0
        )
        unanswerable_rejection = (
            unanswerable_rejected / unanswerable_count if unanswerable_count else 0.0
        )
        held_out_rows = [
            query
            for fold in folds
            for query in fold["held_out_queries"]
        ]
        summary[method_name] = {
            "folds": folds,
            "out_of_fold_test": {
                "query_count": answerable_count + unanswerable_count,
                "answerable_count": answerable_count,
                "unanswerable_count": unanswerable_count,
                "answerable_accepted": answerable_accepted,
                "unanswerable_rejected": unanswerable_rejected,
                "answerable_acceptance": answerable_acceptance,
                "unanswerable_rejection": unanswerable_rejection,
                "false_abstention_rate": 1.0 - answerable_acceptance,
                "false_acceptance_rate": 1.0 - unanswerable_rejection,
                "balanced_accuracy": (
                    answerable_acceptance + unanswerable_rejection
                )
                / 2.0,
            },
            "source_cluster_diagnostics": source_cluster_diagnostics(held_out_rows),
        }
    if context_metrics_inputs_jsonl is not None:
        missing_exports = expected_test_ids - context_exported_ids
        extra_exports = context_exported_ids - expected_test_ids
        if missing_exports or extra_exports:
            raise ValueError(
                "Context-metrics export does not cover the complete untouched test split; "
                f"missing={sorted(missing_exports)}, extra={sorted(extra_exports)}"
            )
        summary["context_metrics_export"] = {
            "path": context_metrics_inputs_jsonl.as_posix(),
            "fold_id": context_export_fold_id,
            "query_count": len(context_exported_ids),
            "expected_query_count": len(expected_test_ids),
        }
    return summary


def _percentile(sorted_values: list[float], probability: float) -> float:
    """Linearly interpolated percentile of an already sorted finite sample."""

    if not sorted_values:
        raise ValueError("Cannot calculate a percentile from an empty sample")
    position = (len(sorted_values) - 1) * probability
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    return (
        sorted_values[lower_index] * (1.0 - fraction)
        + sorted_values[upper_index] * fraction
    )


def source_cluster_diagnostics(
    rows: list[dict[str, Any]],
    *,
    bootstrap_replicates: int = 10_000,
    random_seed: int = 20_261_222,
) -> dict[str, Any]:
    """Measure gate errors by source and bootstrap whole source documents.

    The percentile intervals resample source documents, not individual queries,
    preserving within-document query clustering. With only a few source
    documents these intervals remain exploratory and must not be treated as a
    substitute for a larger independent holdout or human-reviewed labels.
    """

    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    if not rows:
        raise ValueError("At least one held-out query row is required")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source = row.get("scope_source")
        if not isinstance(source, str) or not source:
            raise ValueError("Every held-out query must declare scope_source")
        if not isinstance(row.get("answerable"), bool) or not isinstance(
            row.get("gate_accepted"), bool
        ):
            raise TypeError("Held-out rows require boolean answerable and gate_accepted")
        grouped[source].append(row)

    per_source: dict[str, dict[str, Any]] = {}
    false_acceptance_rates: list[float] = []
    false_abstention_rates: list[float] = []
    for source, source_rows in sorted(grouped.items()):
        positive = [row for row in source_rows if row["answerable"]]
        negative = [row for row in source_rows if not row["answerable"]]
        if not positive or not negative:
            raise ValueError(
                f"Source cluster {source!r} must contain both answerability classes"
            )
        false_acceptances = sum(row["gate_accepted"] for row in negative)
        false_abstentions = sum(not row["gate_accepted"] for row in positive)
        false_acceptance_rate = (
            false_acceptances / len(negative) if negative else None
        )
        false_abstention_rate = (
            false_abstentions / len(positive) if positive else None
        )
        if false_acceptance_rate is not None:
            false_acceptance_rates.append(false_acceptance_rate)
        if false_abstention_rate is not None:
            false_abstention_rates.append(false_abstention_rate)
        per_source[source] = {
            "query_count": len(source_rows),
            "answerable_count": len(positive),
            "unanswerable_count": len(negative),
            "false_acceptances": false_acceptances,
            "false_abstentions": false_abstentions,
            "false_acceptance_rate": false_acceptance_rate,
            "false_abstention_rate": false_abstention_rate,
        }

    if not false_acceptance_rates or not false_abstention_rates:
        raise ValueError("Source clusters must include both answerability classes")

    rng = random.Random(random_seed)
    sources = sorted(grouped)
    bootstrap_false_acceptance: list[float] = []
    bootstrap_false_abstention: list[float] = []
    for _ in range(bootstrap_replicates):
        sampled_sources = [rng.choice(sources) for _ in sources]
        sampled_false_acceptance = [
            per_source[source]["false_acceptance_rate"]
            for source in sampled_sources
        ]
        sampled_false_abstention = [
            per_source[source]["false_abstention_rate"]
            for source in sampled_sources
        ]
        bootstrap_false_acceptance.append(statistics.mean(sampled_false_acceptance))
        bootstrap_false_abstention.append(statistics.mean(sampled_false_abstention))

    bootstrap_false_acceptance.sort()
    bootstrap_false_abstention.sort()
    false_acceptance_rows = [
        row for row in rows if not row["answerable"] and row["gate_accepted"]
    ]
    false_acceptance_top_source_matches = sum(
        bool(row.get("top_results"))
        and row["top_results"][0].get("source") == row["scope_source"]
        for row in false_acceptance_rows
    )
    return {
        "source_count": len(sources),
        "bootstrap_replicates": bootstrap_replicates,
        "random_seed": random_seed,
        "aggregation": "equal_weight_macro_average_per_source_document",
        "bootstrap_method": "percentile_resampling_of_source_documents",
        "false_acceptance_rate": statistics.mean(false_acceptance_rates),
        "false_acceptance_cluster_bootstrap_95": {
            "lower": _percentile(bootstrap_false_acceptance, 0.025),
            "upper": _percentile(bootstrap_false_acceptance, 0.975),
        },
        "false_abstention_rate": statistics.mean(false_abstention_rates),
        "false_abstention_cluster_bootstrap_95": {
            "lower": _percentile(bootstrap_false_abstention, 0.025),
            "upper": _percentile(bootstrap_false_abstention, 0.975),
        },
        "false_acceptance_top_source_match_count": false_acceptance_top_source_matches,
        "false_acceptance_count": len(false_acceptance_rows),
        "false_acceptance_top_source_match_rate": (
            false_acceptance_top_source_matches / len(false_acceptance_rows)
            if false_acceptance_rows
            else None
        ),
        "per_source": per_source,
    }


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

    if all(
        "document_holdout" in result["methods"][method]
        for method in ("dense", "bm25", "hybrid_rrf")
    ):
        lines.extend(
            [
                "## Two-fold source-document holdout and answerability test",
                "",
                "Each fold builds independent calibration and test indexes. Each index contains the six shared repository development documents plus only the external documents assigned to that side of the fold. Calibration-only external documents are never in the test index, and test-only external documents are never in the calibration index. The cutoff is fitted on the calibration-side queries and applied unchanged to the test-side queries. The two folds reverse the source groups, so every external query is evaluated exactly once out of fold. Cosine, BM25, and RRF use separate method-specific cutoffs.",
                "",
                "### Fold-level transfer results",
                "",
                "| Method | Fold | Calibration sources | Held-out sources | Cutoff | Calibration balanced accuracy | Test balanced accuracy | Answerable accepted | Unanswerable rejected |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method in ("dense", "bm25", "hybrid_rrf"):
            holdout = result["methods"][method]["document_holdout"]
            for fold in holdout["folds"]:
                calibration = fold["calibration"]
                held_out = fold["held_out_test"]
                lines.append(
                    f"| {method} | {fold['fold_id']} | "
                    f"{', '.join(Path(path).stem for path in fold['calibration_documents'])} | "
                    f"{', '.join(Path(path).stem for path in fold['test_documents'])} | "
                    f"{format_threshold(calibration['best_in_sample_threshold'])} | "
                    f"{calibration['best_in_sample_balanced_accuracy']:.3f} | "
                    f"{held_out['balanced_accuracy']:.3f} | "
                    f"{held_out['answerable_acceptance']:.1%} | "
                    f"{held_out['unanswerable_rejection']:.1%} |"
                )
        external_query_count = sum(
            fold["held_out_test"]["query_count"]
            for fold in result["methods"]["dense"]["document_holdout"]["folds"]
        )
        lines.extend(
            [
                "",
                f"### Out-of-fold results (all {external_query_count} external queries)",
                "",
                "| Method | Answerable accepted | Unanswerable rejected | False abstention | False acceptance | Balanced accuracy |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method in ("dense", "bm25", "hybrid_rrf"):
            held_out = result["methods"][method]["document_holdout"]["out_of_fold_test"]
            lines.append(
                f"| {method} ({held_out['query_count']} queries; "
                f"{held_out['answerable_count']} positive / {held_out['unanswerable_count']} negative) | "
                f"{held_out['answerable_acceptance']:.1%} | "
                f"{held_out['unanswerable_rejection']:.1%} | "
                f"{held_out['false_abstention_rate']:.1%} | "
                f"{held_out['false_acceptance_rate']:.1%} | "
                f"{held_out['balanced_accuracy']:.3f} |"
            )
        lines.extend(
            [
                "",
                "### Source-cluster uncertainty (exploratory)",
                "",
                "The query-level rates above treat all queries as separate Bernoulli trials. Because questions are grouped within source documents, the following complementary intervals resample whole source documents and macro-average per-source error rates. Only eight external source documents are available, so these intervals are unstable and do not replace a larger independent holdout.",
                "",
                "| Method | Sources | Macro false acceptance | Source-cluster bootstrap 95% CI | Macro false abstention | Source-cluster bootstrap 95% CI |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method in ("dense", "bm25", "hybrid_rrf"):
            cluster = result["methods"][method]["document_holdout"][
                "source_cluster_diagnostics"
            ]
            fa_ci = cluster["false_acceptance_cluster_bootstrap_95"]
            fab_ci = cluster["false_abstention_cluster_bootstrap_95"]
            lines.append(
                f"| {method} | {cluster['source_count']} | "
                f"{cluster['false_acceptance_rate']:.1%} | "
                f"{fa_ci['lower']:.1%}–{fa_ci['upper']:.1%} | "
                f"{cluster['false_abstention_rate']:.1%} | "
                f"{fab_ci['lower']:.1%}–{fab_ci['upper']:.1%} |"
            )
        total_false_acceptances = sum(
            result["methods"][method]["document_holdout"][
                "source_cluster_diagnostics"
            ]["false_acceptance_count"]
            for method in ("dense", "bm25", "hybrid_rrf")
        )
        total_in_scope_top_hits = sum(
            result["methods"][method]["document_holdout"][
                "source_cluster_diagnostics"
            ]["false_acceptance_top_source_match_count"]
            for method in ("dense", "bm25", "hybrid_rrf")
        )
        lines.extend(
            [
                "",
                f"Across all three methods, {total_in_scope_top_hits}/{total_false_acceptances} false acceptances had a top-ranked passage from the query's own source document. These are topical-but-non-answering matches, not primarily cross-source retrieval errors. A source-match rule alone would not solve the evidence-sufficiency problem; a separate answerability or claim-to-passage entailment check is needed.",
                "",
                "#### Per-source error rates",
                "",
                "| Method | Held-out source | Unanswerable accepted | False acceptance | Answerable rejected | False abstention |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for method in ("dense", "bm25", "hybrid_rrf"):
            per_source = result["methods"][method]["document_holdout"][
                "source_cluster_diagnostics"
            ]["per_source"]
            for source, metrics in sorted(per_source.items()):
                lines.append(
                    f"| {method} | {Path(source).stem} | "
                    f"{metrics['false_acceptances']}/{metrics['unanswerable_count']} | "
                    f"{metrics['false_acceptance_rate']:.1%} | "
                    f"{metrics['false_abstentions']}/{metrics['answerable_count']} | "
                    f"{metrics['false_abstention_rate']:.1%} |"
                )
        lines.extend(
            [
                "",
                "#### Held-out false-acceptance case review",
                "",
                "These are unanswerable held-out queries that crossed the threshold calibrated on the opposite source group. They are listed for error analysis only; do not use this test-fold drilldown to retune the threshold.",
                "",
            ]
        )
        for method in ("dense", "bm25", "hybrid_rrf"):
            holdout = result["methods"][method]["document_holdout"]
            false_acceptances = [
                row
                for fold in holdout["folds"]
                for row in fold["held_out_queries"]
                if not row["answerable"] and row["gate_accepted"]
            ]
            lines.extend(
                [
                    f"##### {method} — {len(false_acceptances)} false acceptances",
                    "",
                    "| Query ID | Query | Query source | Top retrieved source | Top score | Calibrated cutoff |",
                    "|---|---|---|---|---:|---:|",
                ]
            )
            for row in sorted(false_acceptances, key=lambda item: item["id"]):
                top_hit = row["top_results"][0] if row["top_results"] else {}
                query_text = str(row["query"]).replace("|", "\\|").replace("\n", " ")
                source_name = Path(row["scope_source"]).stem
                retrieved_source = (
                    Path(top_hit["source"]).stem if top_hit.get("source") else "n/a"
                )
                score = row["gate_score"]
                cutoff = row["gate_threshold"]
                lines.append(
                    f"| {row['id']} | {query_text} | {source_name} | "
                    f"{retrieved_source} | {score:.6f} | {cutoff:.6f} |"
                )
            lines.append("")
        lines.extend(
            [
                "",
                "The out-of-fold table aggregates each source's predictions from the fold in which that source was held out. Different folds use different calibration cutoffs, so this is a grouped cross-validation diagnostic, not one universal cutoff. All labels remain model-authored provisional qrels and require independent human review.",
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


def attach_document_holdout_results(
    methods: dict[str, Any],
    document_holdout: dict[str, Any],
) -> dict[str, Any] | None:
    """Attach per-retriever fold results and return non-method export metadata."""

    context_metrics_export = document_holdout.pop("context_metrics_export", None)
    for method_name, holdout_result in document_holdout.items():
        if method_name not in methods:
            raise ValueError(f"Unknown retrieval method in holdout results: {method_name}")
        methods[method_name]["document_holdout"] = holdout_result
    return context_metrics_export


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
    parser.add_argument(
        "--context-metrics-inputs-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional Git-ignored JSONL export of exact hybrid-RRF passages for "
            "the complete untouched test split"
        ),
    )
    args = parser.parse_args(argv)

    dataset_path = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    report_path = args.report if args.report.is_absolute() else ROOT / args.report
    json_path = args.json if args.json.is_absolute() else ROOT / args.json
    context_metrics_inputs_jsonl = (
        args.context_metrics_inputs_jsonl
        if args.context_metrics_inputs_jsonl is None
        or args.context_metrics_inputs_jsonl.is_absolute()
        else ROOT / args.context_metrics_inputs_jsonl
    )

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
    chunks = chunk_document_paths(documents, dataset["documents"], encoder)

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

    context_metrics_export: dict[str, Any] | None = None
    if dataset["version"] in {"3.0.0", "4.0.0"}:
        document_holdout = evaluate_document_holdout_folds(
            dataset,
            documents,
            encoder,
            evidence_by_query,
            context_metrics_inputs_jsonl=context_metrics_inputs_jsonl,
            dataset_path=dataset_path,
        )
        context_metrics_export = attach_document_holdout_results(methods, document_holdout)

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
        "source_holdout": {
            "split_unit": dataset.get("external_corpus", {}).get("split_unit"),
            "folds": dataset.get("external_corpus", {}).get("folds", []),
        },
        "context_metrics_export": context_metrics_export,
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
    report_display_path = report_path.relative_to(ROOT) if report_path.is_relative_to(ROOT) else report_path
    json_display_path = json_path.relative_to(ROOT) if json_path.is_relative_to(ROOT) else json_path
    print(f"\nSaved report: {report_display_path}")
    print(f"Saved raw results: {json_display_path}")
    qdrant.close()


if __name__ == "__main__":
    main()