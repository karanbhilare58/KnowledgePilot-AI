"""Hybrid retrieval combining dense and BM25 candidates with RRF."""

from __future__ import annotations

from typing import Protocol

from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse


class RetrievalComponent(Protocol):
    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Return ranked retrieval hits for a request."""


class HybridRetriever:
    """Combine dense and lexical rankings, then return the fused top-k.

    Both branches receive the same document and file-type filters. The
    ``score_threshold`` in RetrievalRequest is dense-specific and is applied
    only by the dense component; BM25 scores have a different scale.
    """

    def __init__(
        self,
        dense_retriever: RetrievalComponent,
        bm25_retriever: RetrievalComponent,
        *,
        candidate_k: int = 10,
        rank_constant: int = 60,
    ) -> None:
        if not 1 <= candidate_k <= 50:
            raise ValueError("candidate_k must be between 1 and 50")
        if rank_constant < 0:
            raise ValueError("rank_constant cannot be negative")
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.candidate_k = candidate_k
        self.rank_constant = rank_constant

    @property
    def max_query_tokens(self) -> int | None:
        """Forward the dense encoder's query-token limit when available."""

        value = getattr(self.dense_retriever, "max_query_tokens", None)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def count_query_tokens(self, query: str) -> int:
        """Use the dense branch's tokenizer to count the shared query."""

        counter = getattr(self.dense_retriever, "count_query_tokens", None)
        if not callable(counter):
            raise TypeError("The dense retriever cannot count query tokens")
        return counter(query)

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Retrieve from both branches and combine their ranked candidates."""

        if request.document_ids == [] or request.file_types == []:
            return RetrievalResponse(query=request.query, result_count=0, results=[])

        candidate_request = request.model_copy(
            update={"top_k": self.candidate_k}
        )
        dense_response = self.dense_retriever.retrieve(candidate_request)
        bm25_response = self.bm25_retriever.retrieve(candidate_request)
        hits = reciprocal_rank_fusion(
            [dense_response.results, bm25_response.results],
            limit=request.top_k,
            rank_constant=self.rank_constant,
        )
        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )