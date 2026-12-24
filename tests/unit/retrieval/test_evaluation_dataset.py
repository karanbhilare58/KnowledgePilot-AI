import csv
import json
from pathlib import Path

import pytest

from backend.ingestion.chunking.schema import Chunk
from experiments.retrieval.evaluation_metrics import GoldEvidenceSpan
from experiments.retrieval.run_retrieval_evaluation import (
    attach_document_holdout_results,
    build_source_split_document_paths,
    load_documents,
    load_evaluation_dataset,
    resolve_evidence_labels,
    validate_chunk_label_separation,
)

ROOT = Path(__file__).resolve().parents[3]
DATASET_V3_PATH = ROOT / "experiments/retrieval/evaluation_dataset_v3.json"
DATASET_V4_PATH = ROOT / "experiments/retrieval/evaluation_dataset_v4.json"
RESULT_V4_PATH = ROOT / "experiments/retrieval/evaluation_v4_results.json"


def make_chunk(chunk_id: str, source: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        chunk_index=0,
        filename=f"{chunk_id}.md",
        file_type="md",
        content="A representative passage with enough content.",
        page_number=None,
        start_char=0,
        end_char=100,
        token_count=8,
        tokenizer="test",
        metadata={"source_path": source},
    )


def test_attach_document_holdout_results_separates_context_export_metadata() -> None:
    methods = {
        name: {} for name in ("dense", "bm25", "hybrid_rrf")
    }
    document_holdout = {
        "dense": {"fold_count": 2},
        "bm25": {"fold_count": 2},
        "hybrid_rrf": {"fold_count": 2},
        "context_metrics_export": {"fold_id": "fold_a", "query_count": 32},
    }

    export = attach_document_holdout_results(methods, document_holdout)

    assert export == {"fold_id": "fold_a", "query_count": 32}
    assert methods["dense"]["document_holdout"] == {"fold_count": 2}
    assert methods["bm25"]["document_holdout"] == {"fold_count": 2}
    assert methods["hybrid_rrf"]["document_holdout"] == {"fold_count": 2}
    assert document_holdout == {
        "dense": {"fold_count": 2},
        "bm25": {"fold_count": 2},
        "hybrid_rrf": {"fold_count": 2},
    }


def test_expanded_dataset_has_expected_answerable_and_unanswerable_mix():
    dataset = load_evaluation_dataset()

    assert dataset["version"] == "2.1.0"
    assert len(dataset["queries"]) == 54
    assert sum(query["answerable"] for query in dataset["queries"]) == 26
    assert sum(not query["answerable"] for query in dataset["queries"]) == 28


def test_all_gold_evidence_spans_resolve_against_normalized_source_documents():
    dataset = load_evaluation_dataset()
    documents = load_documents(dataset["documents"])

    labels = resolve_evidence_labels(dataset, documents)

    assert len(labels) == 54
    assert sum(len(spans) for spans in labels.values()) == 28
    assert all(
        span.start_char < span.end_char
        for spans in labels.values()
        for span in spans
    )


def test_multievidence_queries_use_distinct_source_documents():
    dataset = load_evaluation_dataset()
    queries = [
        item for item in dataset["queries"] if item["query_type"] == "multi_evidence"
    ]

    assert {item["id"] for item in queries} == {"Q021", "Q023"}
    for query in queries:
        assert len(query["relevant_evidence"]) == 2
        assert len({item["source"] for item in query["relevant_evidence"]}) == 2


def test_dataset_contains_required_query_types():
    dataset = load_evaluation_dataset()
    query_types = {item["query_type"] for item in dataset["queries"]}

    assert {
        "exact_identifier",
        "paraphrase",
        "conceptual",
        "multi_evidence",
        "unanswerable",
    }.issubset(query_types)


def test_unanswerable_queries_explain_their_corpus_scope():
    dataset = load_evaluation_dataset()
    negative_queries = [
        item for item in dataset["queries"] if not item["answerable"]
    ]

    assert len(negative_queries) == 28
    assert all(item["query_type"] == "unanswerable" for item in negative_queries)
    assert all(item["unanswerable_reason"].strip() for item in negative_queries)
    assert all(not item["relevant_evidence"] for item in negative_queries)
    assert "not necessarily that the fact does not exist elsewhere" in dataset[
        "unanswerable_scope"
    ]


def test_external_dataset_v3_has_disjoint_calibration_and_test_query_splits():
    dataset = load_evaluation_dataset(DATASET_V3_PATH)

    assert dataset["version"] == "3.0.0"
    assert len(dataset["documents"]) == 10
    assert len(dataset["queries"]) == 86
    assert len(dataset["document_metadata"]) == 4

    by_split = {
        split: [item for item in dataset["queries"] if item["split"] == split]
        for split in ("development", "calibration", "test")
    }
    assert (len(by_split["development"]), len(by_split["calibration"]), len(by_split["test"])) == (54, 16, 16)
    for split in ("calibration", "test"):
        assert sum(item["answerable"] for item in by_split[split]) == 8
        assert sum(not item["answerable"] for item in by_split[split]) == 8

    calibration_ids = {item["id"] for item in by_split["calibration"]}
    test_ids = {item["id"] for item in by_split["test"]}
    assert calibration_ids.isdisjoint(test_ids)
    assert dataset["external_corpus"]["provisional_qrel_status"] == (
        "model_authored_requires_human_review"
    )
    assert dataset["external_corpus"]["split_unit"] == "source_document"
    folds = dataset["external_corpus"]["folds"]
    assert [fold["fold_id"] for fold in folds] == ["fold_a", "fold_b"]
    for fold in folds:
        calibration_fold_sources = set(fold["calibration_source_documents"])
        test_fold_sources = set(fold["test_source_documents"])
        assert calibration_fold_sources.isdisjoint(test_fold_sources)
        assert calibration_fold_sources | test_fold_sources == set(
            dataset["document_metadata"]
        )
        for source_group in (calibration_fold_sources, test_fold_sources):
            scoped_queries = [
                item
                for item in dataset["queries"]
                if item.get("scope_source") in source_group
            ]
            assert sum(item["answerable"] for item in scoped_queries) == 8
            assert sum(not item["answerable"] for item in scoped_queries) == 8
    for query in (item for item in dataset["queries"] if item.get("scope_source")):
        held_out_folds = sum(
            query["scope_source"] in set(fold["test_source_documents"])
            for fold in folds
        )
        assert held_out_folds == 1

    calibration_sources = set(
        dataset["external_corpus"]["calibration_source_documents"]
    )
    test_sources = set(dataset["external_corpus"]["test_source_documents"])
    assert calibration_sources.isdisjoint(test_sources)
    assert calibration_sources | test_sources == set(dataset["document_metadata"])
    for split, expected_sources in (
        ("calibration", calibration_sources),
        ("test", test_sources),
    ):
        observed_sources = {item["scope_source"] for item in by_split[split]}
        assert observed_sources == expected_sources
        for item in by_split[split]:
            if item["answerable"]:
                assert {label["source"] for label in item["relevant_evidence"]} == {
                    item["scope_source"]
                }


def test_external_dataset_v3_evidence_spans_resolve_exactly():
    dataset = load_evaluation_dataset(DATASET_V3_PATH)
    documents = load_documents(dataset["documents"])

    labels = resolve_evidence_labels(dataset, documents)

    assert len(labels) == 86
    assert sum(len(spans) for spans in labels.values()) == 44
    external_queries = [
        item for item in dataset["queries"] if item["id"].startswith("Q0") and int(item["id"][1:]) >= 55
    ]
    assert len(external_queries) == 32
    assert all(item["relevant_evidence"] for item in external_queries if item["answerable"])
    assert all(not item["relevant_evidence"] for item in external_queries if not item["answerable"])


def test_external_source_metadata_records_pinned_revisions_and_licenses():
    dataset = load_evaluation_dataset(DATASET_V3_PATH)

    for metadata in dataset["document_metadata"].values():
        assert len(metadata["commit"]) == 40
        assert metadata["url"].startswith("https://github.com/")
        assert metadata["license"] in {"MIT", "Apache-2.0", "CC BY 4.0"}


def test_external_human_review_worksheet_tracks_scope_and_pending_status():
    dataset = load_evaluation_dataset(DATASET_V4_PATH)
    worksheet_path = ROOT / "experiments/retrieval/corpus/HUMAN_QREL_REVIEW.csv"
    with worksheet_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    assert len(rows) == 64
    query_by_id = {item["id"]: item for item in dataset["queries"]}
    for row in rows:
        query = query_by_id[row["query_id"]]
        assert row["split"] == query["split"]
        assert row["fold_b_split"] == (
            "test" if row["split"] == "calibration" else "calibration"
        )
        assert row["source_document"] == query["scope_source"]
        assert row["review_status"] == "pending"
        assert not row["reviewer_answerability"]
        assert not row["reviewer_evidence_or_reason"]


def test_external_dataset_v4_has_eight_sources_and_balanced_grouped_folds():
    dataset = load_evaluation_dataset(DATASET_V4_PATH)

    assert dataset["version"] == "4.0.0"
    assert len(dataset["documents"]) == 14
    assert len(dataset["document_metadata"]) == 8
    assert len(dataset["queries"]) == 118
    assert sum(item["answerable"] for item in dataset["queries"]) == 58
    assert sum(not item["answerable"] for item in dataset["queries"]) == 60

    external = [item for item in dataset["queries"] if item.get("scope_source")]
    assert len(external) == 64
    assert sum(item["answerable"] for item in external) == 32
    assert sum(not item["answerable"] for item in external) == 32

    source_counts = {}
    for source in dataset["document_metadata"]:
        selected = [item for item in external if item["scope_source"] == source]
        source_counts[source] = (
            sum(item["answerable"] for item in selected),
            sum(not item["answerable"] for item in selected),
        )
    assert set(source_counts.values()) == {(4, 4)}

    folds = dataset["external_corpus"]["folds"]
    assert len(folds) == 2
    assert [fold["fold_id"] for fold in folds] == ["fold_a", "fold_b"]
    all_external_sources = set(dataset["document_metadata"])
    for fold in folds:
        calibration_sources = set(fold["calibration_source_documents"])
        test_sources = set(fold["test_source_documents"])
        assert len(calibration_sources) == len(test_sources) == 4
        assert calibration_sources.isdisjoint(test_sources)
        assert calibration_sources | test_sources == all_external_sources
        for source_group in (calibration_sources, test_sources):
            selected = [item for item in external if item["scope_source"] in source_group]
            assert len(selected) == 32
            assert sum(item["answerable"] for item in selected) == 16
            assert sum(not item["answerable"] for item in selected) == 16

    for item in external:
        held_out_count = sum(
            item["scope_source"] in set(fold["test_source_documents"])
            for fold in folds
        )
        assert held_out_count == 1
        assert item["fold_b_split"] == (
            "test" if item["split"] == "calibration" else "calibration"
        )


def test_external_dataset_v4_all_positive_evidence_spans_resolve_uniquely():
    dataset = load_evaluation_dataset(DATASET_V4_PATH)
    documents = load_documents(dataset["documents"])
    labels = resolve_evidence_labels(dataset, documents)

    assert len(labels) == 118
    assert sum(len(spans) for spans in labels.values()) == 60
    assert sum(
        len(item["relevant_evidence"])
        for item in dataset["queries"]
        if item.get("scope_source")
    ) == 32


def test_saved_v4_source_holdout_report_retains_gate_decisions_and_query_scores():
    dataset = load_evaluation_dataset(DATASET_V4_PATH)
    report = json.loads(RESULT_V4_PATH.read_text(encoding="utf-8"))
    expected_ids = {
        item["id"]
        for item in dataset["queries"]
        if item.get("scope_source")
    }

    assert report["dataset_version"] == "4.0.0"
    for method in ("dense", "bm25", "hybrid_rrf"):
        holdout = report["methods"][method]["document_holdout"]
        rows = [
            row
            for fold in holdout["folds"]
            for row in fold["held_out_queries"]
        ]
        assert len(rows) == 64
        assert {row["id"] for row in rows} == expected_ids
        assert holdout["source_cluster_diagnostics"]["source_count"] == 8

        for fold in holdout["folds"]:
            test_sources = set(fold["test_documents"])
            calibration_sources = set(fold["calibration_documents"])
            assert len(fold["held_out_queries"]) == 32
            assert len(fold["calibration_queries"]) == 32
            assert all(
                row["scope_source"] in test_sources
                for row in fold["held_out_queries"]
            )
            assert all(
                row["scope_source"] in calibration_sources
                for row in fold["calibration_queries"]
            )
            threshold = fold["held_out_test"]["threshold_from_calibration"]
            for row in fold["held_out_queries"]:
                expected_acceptance = (
                    row["gate_score"] is not None and row["gate_score"] >= threshold
                )
                assert row["gate_threshold"] == threshold
                assert row["gate_accepted"] is expected_acceptance

    false_acceptance_count = sum(
        report["methods"][method]["document_holdout"]["source_cluster_diagnostics"][
            "false_acceptance_count"
        ]
        for method in ("dense", "bm25", "hybrid_rrf")
    )
    in_scope_top_hit_count = sum(
        report["methods"][method]["document_holdout"]["source_cluster_diagnostics"][
            "false_acceptance_top_source_match_count"
        ]
        for method in ("dense", "bm25", "hybrid_rrf")
    )
    markdown_report = (ROOT / "experiments/retrieval/evaluation_v4_results.md").read_text(
        encoding="utf-8"
    )
    assert false_acceptance_count == 31
    assert in_scope_top_hit_count == false_acceptance_count
    assert "31/31 false acceptances had a top-ranked passage" in markdown_report


def test_external_dataset_v4_metadata_is_pinned_and_licensed():
    dataset = load_evaluation_dataset(DATASET_V4_PATH)
    allowed_licenses = {
        "MIT",
        "Apache-2.0",
        "CC BY 4.0",
        "PostgreSQL License",
    }
    for path, metadata in dataset["document_metadata"].items():
        assert len(metadata["commit"]) == 40
        assert metadata["url"].startswith("https://github.com/")
        assert metadata["license"] in allowed_licenses
        assert path.endswith(".sgml") == (metadata["license"] == "PostgreSQL License")
    postgres = next(
        item
        for path, item in dataset["document_metadata"].items()
        if path.endswith("postgresql_indexes.sgml")
    )
    assert postgres["source_release"] == "PostgreSQL 18.7 (REL_18_7)"


def test_external_dataset_v4_split_indexes_exclude_opposite_source_documents():
    dataset = load_evaluation_dataset(DATASET_V4_PATH)
    all_docs = dataset["documents"]
    for fold in dataset["external_corpus"]["folds"]:
        common, calibration, test = build_source_split_document_paths(all_docs, fold)
        calibration_sources = set(fold["calibration_source_documents"])
        test_sources = set(fold["test_source_documents"])
        assert len(common) == 6
        assert len(calibration) == len(test) == 10
        assert set(calibration) == set(common) | calibration_sources
        assert set(test) == set(common) | test_sources
        assert set(calibration).isdisjoint(test_sources)
        assert set(test).isdisjoint(calibration_sources)


def test_external_dataset_v3_rejects_source_document_leakage(tmp_path):
    import json

    dataset = load_evaluation_dataset(DATASET_V3_PATH)
    dataset["external_corpus"]["test_source_documents"].append(
        dataset["external_corpus"]["calibration_source_documents"][0]
    )
    invalid_path = tmp_path / "invalid_dataset.json"
    invalid_path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="must be disjoint"):
        load_evaluation_dataset(invalid_path)


def test_source_holdout_indexes_exclude_the_opposite_fold_documents():
    dataset = load_evaluation_dataset(DATASET_V3_PATH)
    fold = dataset["external_corpus"]["folds"][0]

    common, calibration, test = build_source_split_document_paths(
        dataset["documents"], fold
    )

    assert set(common).isdisjoint(set(fold["calibration_source_documents"]))
    assert set(common).isdisjoint(set(fold["test_source_documents"]))
    assert set(calibration) == set(common) | set(fold["calibration_source_documents"])
    assert set(test) == set(common) | set(fold["test_source_documents"])
    assert set(calibration).isdisjoint(set(fold["test_source_documents"]))
    assert set(test).isdisjoint(set(fold["calibration_source_documents"]))


def test_external_dataset_v3_rejects_overlapping_fold_sources(tmp_path):
    import json

    dataset = load_evaluation_dataset(DATASET_V3_PATH)
    dataset["external_corpus"]["folds"][0]["test_source_documents"].append(
        dataset["external_corpus"]["folds"][0]["calibration_source_documents"][0]
    )
    invalid_path = tmp_path / "invalid_fold.json"
    invalid_path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="Fold fold_a calibration/test sources must be disjoint"):
        load_evaluation_dataset(invalid_path)


def test_external_dataset_v3_rejects_query_scoped_to_wrong_document(tmp_path):
    import json

    dataset = load_evaluation_dataset(DATASET_V3_PATH)
    test_query = next(item for item in dataset["queries"] if item["split"] == "test")
    test_query["scope_source"] = dataset["external_corpus"][
        "calibration_source_documents"
    ][0]
    invalid_path = tmp_path / "invalid_dataset.json"
    invalid_path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="evidence must match its scope_source"):
        load_evaluation_dataset(invalid_path)


def test_multievidence_labels_must_not_collapse_into_the_same_chunk():
    queries = [{"id": "Q1"}]
    evidence = {
        "Q1": [
            GoldEvidenceSpan("source.md", 10, 20, 3),
            GoldEvidenceSpan("source.md", 30, 40, 2),
        ]
    }

    try:
        validate_chunk_label_separation(
            queries,
            evidence,
            [make_chunk("one", "source.md")],
        )
    except ValueError as exc:
        assert "same chunk" in str(exc)
    else:
        raise AssertionError("Expected overlapping gold labels to be rejected")


def test_multievidence_labels_from_separate_sources_are_valid():
    queries = [{"id": "Q1"}]
    evidence = {
        "Q1": [
            GoldEvidenceSpan("source-a.md", 10, 20, 3),
            GoldEvidenceSpan("source-b.md", 30, 40, 2),
        ]
    }

    validate_chunk_label_separation(
        queries,
        evidence,
        [make_chunk("one", "source-a.md"), make_chunk("two", "source-b.md")],
    )