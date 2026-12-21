"""Rerank a bounded candidate list returned by another retriever."""

from __future__ import annotations

import math
from typing import Protocol

from backend.retrieval.hybrid import RetrievalComponent
from backend.retrieval.schema import RetrievalHit, RetrievalRequest, RetrievalResponse


class QueryPassageScorer(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Score each passage's relevance to the query in input order."""


class RerankingRetriever:
    """Apply a cross-encoder to candidates, then return the final top-k.

    The base retriever can be HybridRetriever, DenseRetriever, or another
    component that follows the retrieval request/response contract.
    """

    def __init__(
        self,
        base_retriever: RetrievalComponent,
        reranker: QueryPassageScorer,
        *,
        candidate_k: int = 20,
    ) -> None:
        if not 1 <= candidate_k <= 50:
            raise ValueError("candidate_k must be between 1 and 50")
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    @property
    def max_query_tokens(self) -> int | None:
        """Forward the base retriever's query-token limit when available."""

        value = getattr(self.base_retriever, "max_query_tokens", None)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def count_query_tokens(self, query: str) -> int:
        """Delegate query counting to the base retriever's embedding path."""

        counter = getattr(self.base_retriever, "count_query_tokens", None)
        if not callable(counter):
            raise TypeError("The base retriever cannot count query tokens")
        return counter(query)

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Fetch candidates, score query-passage pairs, and sort by relevance."""

        if request.document_ids == [] or request.file_types == []:
            return RetrievalResponse(query=request.query, result_count=0, results=[])

        # Always retrieve at least the number the caller ultimately requested.
        candidate_limit = max(self.candidate_k, request.top_k)
        candidate_request = request.model_copy(update={"top_k": candidate_limit})
        candidates = self.base_retriever.retrieve(candidate_request)
        if not candidates.results:
            return RetrievalResponse(query=request.query, result_count=0, results=[])

        scores = self.reranker.score(
            request.query,
            [hit.text for hit in candidates.results],
        )
        if len(scores) != len(candidates.results):
            raise RuntimeError(
                "Reranker must return exactly one score per candidate passage"
            )
        if any(not math.isfinite(float(score)) for score in scores):
            raise RuntimeError("Reranker returned a non-finite score")

        indexed = list(zip(candidates.results, scores))
        indexed.sort(key=lambda pair: (-float(pair[1]), pair[0].chunk_id))

        hits: list[RetrievalHit] = []
        for rank, (hit, score) in enumerate(indexed[: request.top_k], start=1):
            hits.append(
                hit.model_copy(
                    update={
                        "rank": rank,
                        "score": float(score),
                        "score_type": "reranker",
                        "retrieval_score": hit.score,
                        "retrieval_rank": hit.rank,
                    }
                )
            )

        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )