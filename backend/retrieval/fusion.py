"""Rank-based fusion algorithms for independent retrieval result lists."""

from collections.abc import Sequence

from backend.retrieval.schema import RetrievalHit


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalHit]],
    *,
    limit: int = 5,
    rank_constant: int = 60,
) -> list[RetrievalHit]:
    """Fuse ranked lists using RRF without comparing their raw scores.

    For each unique chunk, each input ranking contributes
    ``1 / (rank_constant + rank)``. Duplicate chunk IDs within one input list
    contribute only once. Returned scores are RRF scores, not cosine or BM25
    similarities.
    """

    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    if rank_constant < 0:
        raise ValueError("rank_constant cannot be negative")

    fused_scores: dict[str, float] = {}
    canonical_hits: dict[str, RetrievalHit] = {}

    for ranking in rankings:
        seen_in_ranking: set[str] = set()
        for rank, hit in enumerate(ranking, start=1):
            if hit.chunk_id in seen_in_ranking:
                continue
            seen_in_ranking.add(hit.chunk_id)
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + (
                1.0 / (rank_constant + rank)
            )
            canonical_hits.setdefault(hit.chunk_id, hit)

    ranked = sorted(
        fused_scores,
        key=lambda chunk_id: (-fused_scores[chunk_id], chunk_id),
    )[:limit]

    return [
        canonical_hits[chunk_id].model_copy(
            update={
                "rank": rank,
                "score": fused_scores[chunk_id],
                "score_type": "rrf",
            }
        )
        for rank, chunk_id in enumerate(ranked, start=1)
    ]