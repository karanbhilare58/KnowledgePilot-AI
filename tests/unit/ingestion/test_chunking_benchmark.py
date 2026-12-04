from backend.ingestion.chunking import chunk_document
from backend.ingestion.schema import Document
from experiments.chunking.run_benchmark import (
    bm25_scores,
    evaluate_queries,
    load_benchmark_config,
    load_documents,
)


def test_benchmark_corpus_and_labeled_evidence_are_valid():
    config = load_benchmark_config()
    documents = load_documents(config["documents"])

    assert len(documents) == len(config["documents"])
    for query in config["queries"]:
        assert query["source"] in documents
        assert query["evidence"] in documents[query["source"]].content


def test_bm25_scores_exact_lexical_match_above_unrelated_chunk():
    documents = [
        Document(
            filename="match.txt",
            file_type="txt",
            content="Vector embeddings support semantic retrieval.",
        ),
        Document(
            filename="other.txt",
            file_type="txt",
            content="The database stores account configuration settings.",
        ),
    ]
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document, chunk_size=50, chunk_overlap=0)
    ]

    scores = bm25_scores("vector embeddings retrieval", chunks)

    assert len(scores) == 2
    assert scores[0] > scores[1]


def test_evaluation_metrics_are_bounded_and_evidence_can_be_found():
    source = "sample.txt"
    document = Document(
        filename=source,
        file_type="txt",
        content="The retrieval system uses hybrid search for technical documents.",
        metadata={"source_path": source},
    )
    chunks = chunk_document(document, chunk_size=20, chunk_overlap=0)
    queries = [
        {
            "query": "What search method is used for technical documents?",
            "source": source,
            "evidence": "hybrid search",
        }
    ]

    metrics = evaluate_queries({source: document}, chunks, queries)

    assert metrics["query_count"] == 1
    assert 0.0 <= metrics["hit_at_1"] <= 1.0
    assert 0.0 <= metrics["hit_at_3"] <= 1.0
    assert 0.0 <= metrics["hit_at_5"] <= 1.0
    assert 0.0 <= metrics["mrr_at_5"] <= 1.0
    assert metrics["hit_at_5"] == 1.0