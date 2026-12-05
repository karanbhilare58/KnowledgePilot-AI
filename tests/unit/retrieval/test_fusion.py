import pytest

from backend.retrieval import RetrievalHit, reciprocal_rank_fusion


def make_hit(chunk_id: str, rank: int) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        filename=f"{chunk_id}.txt",
        file_type="txt",
        text=f"Text for {chunk_id}",
        chunk_index=0,
        score=0.8,
        score_type="cosine",
        citation=f"{chunk_id}.txt",
        start_char=0,
        end_char=10,
    )


def test_rrf_rewards_chunks_appearing_in_both_rankings():
    shared = make_hit("shared", 1)
    dense_only = make_hit("dense-only", 2)
    lexical_only = make_hit("lexical-only", 2)

    results = reciprocal_rank_fusion(
        [[shared, dense_only], [shared, lexical_only]],
        limit=3,
        rank_constant=60,
    )

    assert results[0].chunk_id == "shared"
    assert results[0].score_type == "rrf"
    assert results[0].score == pytest.approx(2 / 61)
    assert [hit.rank for hit in results] == [1, 2, 3]


def test_rrf_deduplicates_chunk_ids_within_each_input_ranking():
    repeated = make_hit("same", 1)
    later = repeated.model_copy(update={"rank": 2})

    results = reciprocal_rank_fusion([[repeated, later]], rank_constant=60)

    assert len(results) == 1
    assert results[0].score == pytest.approx(1 / 61)


def test_rrf_empty_input_returns_no_results():
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_validates_configuration():
    with pytest.raises(ValueError, match="limit"):
        reciprocal_rank_fusion([], limit=0)
    with pytest.raises(ValueError, match="rank_constant"):
        reciprocal_rank_fusion([], rank_constant=-1)