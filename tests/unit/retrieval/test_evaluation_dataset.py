from backend.ingestion.chunking.schema import Chunk
from experiments.chunking.run_benchmark import load_documents
from experiments.retrieval.evaluation_metrics import GoldEvidenceSpan
from experiments.retrieval.run_retrieval_evaluation import (
    load_evaluation_dataset,
    resolve_evidence_labels,
    validate_chunk_label_separation,
)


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