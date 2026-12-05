import pytest

from backend.retrieval.schema import RetrievalHit
from experiments.retrieval.evaluation_metrics import (
    GoldEvidenceSpan,
    evaluate_ranked_hits,
    evaluate_threshold_policy,
    summarize_score_thresholds,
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


def test_score_threshold_diagnostic_detects_separable_score_ranges():
    result = summarize_score_thresholds(
        [
            {"answerable": True, "top_results": [{"score": 0.91, "score_type": "cosine"}]},
            {"answerable": True, "top_results": [{"score": 0.82, "score_type": "cosine"}]},
            {"answerable": False, "top_results": [{"score": 0.31, "score_type": "cosine"}]},
            {"answerable": False, "top_results": [{"score": 0.24, "score_type": "cosine"}]},
        ]
    )

    assert result["score_type"] == "cosine"
    assert result["ranges_overlap"] is False
    assert result["separable_in_correct_direction"] is True
    assert result["best_in_sample_balanced_accuracy"] == 1.0
    assert result["best_in_sample_answerable_acceptance"] == 1.0
    assert result["best_in_sample_unanswerable_rejection"] == 1.0
    assert result["best_in_sample_threshold"] == pytest.approx(0.565)


def test_score_threshold_diagnostic_reports_overlap_and_does_not_claim_separation():
    result = summarize_score_thresholds(
        [
            {"answerable": True, "top_results": [{"score": 0.85, "score_type": "cosine"}]},
            {"answerable": True, "top_results": [{"score": 0.45, "score_type": "cosine"}]},
            {"answerable": False, "top_results": [{"score": 0.73, "score_type": "cosine"}]},
            {"answerable": False, "top_results": [{"score": 0.38, "score_type": "cosine"}]},
        ]
    )

    assert result["ranges_overlap"] is True
    assert result["separable_in_correct_direction"] is False
    assert result["best_in_sample_balanced_accuracy"] < 1.0


def test_score_threshold_diagnostic_counts_no_candidates_as_fail_closed_rejections():
    result = summarize_score_thresholds(
        [
            {"answerable": True, "top_results": [{"score": 0.9, "score_type": "cosine"}]},
            {"answerable": True, "top_results": []},
            {"answerable": False, "top_results": []},
            {"answerable": False, "top_results": [{"score": 0.2, "score_type": "cosine"}]},
        ]
    )

    assert result["answerable_without_candidates"] == 1
    assert result["unanswerable_without_candidates"] == 1
    assert result["best_in_sample_answerable_acceptance"] == 0.5
    assert result["best_in_sample_unanswerable_rejection"] == 1.0


def test_score_threshold_diagnostic_rejects_mixed_score_types():
    with pytest.raises(ValueError, match="one score type at a time"):
        summarize_score_thresholds(
            [
                {"answerable": True, "top_results": [{"score": 0.9, "score_type": "cosine"}]},
                {"answerable": False, "top_results": [{"score": 0.1, "score_type": "rrf"}]},
            ]
        )


def test_score_threshold_diagnostic_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="finite"):
        summarize_score_thresholds(
            [{"answerable": True, "top_results": [{"score": float("inf"), "score_type": "cosine"}]}]
        )


def test_held_out_threshold_evaluation_applies_cutoff_without_re_tuning():
    result = evaluate_threshold_policy(
        [
            {"answerable": True, "top_results": [{"score": 0.8, "score_type": "cosine"}]},
            {"answerable": True, "top_results": [{"score": 0.4, "score_type": "cosine"}]},
            {"answerable": False, "top_results": [{"score": 0.5, "score_type": "cosine"}]},
            {"answerable": False, "top_results": []},
        ],
        threshold=0.6,
        score_type="cosine",
    )

    assert result["threshold_from_calibration"] == 0.6
    assert result["answerable_acceptance"] == 0.5
    assert result["unanswerable_rejection"] == 1.0
    assert result["false_abstention_rate"] == 0.5
    assert result["false_acceptance_rate"] == 0.0
    assert result["balanced_accuracy"] == 0.75
    assert result["no_candidate_count"] == 1


def test_held_out_threshold_evaluation_rejects_a_different_score_type():
    with pytest.raises(ValueError, match="calibrated score type"):
        evaluate_threshold_policy(
            [
                {"answerable": True, "top_results": [{"score": 0.1, "score_type": "rrf"}]}
            ],
            threshold=0.03,
            score_type="cosine",
        )


def test_held_out_threshold_evaluation_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        evaluate_threshold_policy(
            [{"answerable": True, "top_results": [{"score": float("nan"), "score_type": "cosine"}]}],
            threshold=0.5,
            score_type="cosine",
        )