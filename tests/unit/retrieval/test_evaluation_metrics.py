import pytest

from backend.retrieval.schema import RetrievalHit
from experiments.retrieval.evaluation_metrics import (
    GoldEvidenceSpan,
    evaluate_ranked_hits,
)


def make_hit(
    source: str,
    start: int,
    end: int,
    *,
    rank: int,
) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        chunk_id=f"chunk-{rank}",
        document_id="doc-1",
        filename="source.md",
        file_type="md",
        text="evidence passage",
        chunk_index=rank - 1,
        score=1.0 / rank,
        citation="source.md",
        start_char=start,
        end_char=end,
        metadata={"source_path": source},
    )


def test_metrics_rewards_relevant_evidence_at_first_rank():
    gold = [GoldEvidenceSpan("guide.md", 10, 20, 3)]
    hits = [make_hit("other.md", 0, 50, rank=1), make_hit("guide.md", 0, 30, rank=2)]

    result = evaluate_ranked_hits(hits, gold)

    assert result["hit_at_1"] == 0
    assert result["hit_at_3"] == 1
    assert result["precision_at_3"] == pytest.approx(1 / 3)
    assert result["recall_at_3"] == 1
    assert result["mrr"] == pytest.approx(0.5)
    assert result["ndcg_at_3"] == pytest.approx(1 / 1.5849625007)


def test_metrics_tracks_multiple_gold_spans_and_graded_relevance():
    gold = [
        GoldEvidenceSpan("a.md", 10, 20, 3),
        GoldEvidenceSpan("b.md", 10, 20, 2),
    ]
    hits = [
        make_hit("b.md", 0, 30, rank=1),
        make_hit("a.md", 0, 30, rank=2),
    ]

    result = evaluate_ranked_hits(hits, gold)

    assert result["recall_at_1"] == 0.5
    assert result["recall_at_3"] == 1.0
    assert result["ndcg_at_3"] < 1.0  # The higher-grade evidence was ranked second.
    assert result["mrr"] == 1.0


def test_overlapping_duplicate_chunks_do_not_count_the_same_gold_twice():
    gold = [GoldEvidenceSpan("guide.md", 10, 20, 3)]
    hits = [
        make_hit("guide.md", 0, 30, rank=1),
        make_hit("guide.md", 5, 25, rank=2),
    ]

    result = evaluate_ranked_hits(hits, gold, cutoffs=(1, 2, 3))

    assert result["recall_at_2"] == 1.0
    assert result["precision_at_2"] == 0.5
    assert result["ndcg_at_2"] == 1.0


def test_unanswerable_query_has_zero_relevance_metrics():
    hits = [make_hit("guide.md", 0, 30, rank=1)]

    result = evaluate_ranked_hits(hits, [])

    assert result["mrr"] == 0.0
    assert result["recall_at_5"] == 0.0
    assert result["ndcg_at_5"] == 0.0


def test_metrics_rejects_invalid_cutoffs_and_grades():
    with pytest.raises(ValueError, match="cutoffs"):
        evaluate_ranked_hits([], [], cutoffs=(1, 1))
    with pytest.raises(ValueError, match="grades"):
        evaluate_ranked_hits([], [GoldEvidenceSpan("a.md", 0, 1, 4)])