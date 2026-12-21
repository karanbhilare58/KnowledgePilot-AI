"""Bounded multi-query retrieval refinement with reciprocal-rank fusion."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, field_validator

from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.hybrid import RetrievalComponent
from backend.retrieval.schema import RetrievalRequest, RetrievalResponse

MAX_REFINEMENT_QUERIES = 2


class QueryRefinementResult(BaseModel):
    """Validated alternative search queries returned by a query refiner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Required but may be empty; enforce the cap after normalization so
    # duplicate model outputs do not consume the distinct-query budget.
    queries: list[str]

    @field_validator("queries")
    @classmethod
    def normalize_queries(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for value in values:
            query = value.strip()
            if not query:
                raise ValueError("Refinement queries cannot be empty")
            if len(query) > 2_000:
                raise ValueError("Refinement queries cannot exceed 2,000 characters")
            key = query.casefold()
            if key not in seen:
                normalized.append(query)
                seen.add(key)
        if len(normalized) > MAX_REFINEMENT_QUERIES:
            raise ValueError(
                f"At most {MAX_REFINEMENT_QUERIES} distinct refinement "
                "queries are allowed"
            )
        return normalized


class QueryRefiner(Protocol):
    """Interface for deterministic fakes and model-backed query refiners."""

    def refine(
        self,
        query: str,
        initial_results: RetrievalResponse,
        *,
        max_queries: int,
    ) -> QueryRefinementResult:
        """Suggest up to ``max_queries`` focused alternatives to ``query``."""


class QueryRefinementRetriever:
    """Run one bounded refinement round around an existing retriever.

    The original request is always searched first. A refiner may then provide
    at most two alternative queries, each searched with the same authorization
    and file-type filters as the original request. Candidate rankings are fused
    with RRF; raw scores from different queries are never compared.

    The class does not decide whether evidence is sufficient. Its output is
    passed to the existing evidence gate, which remains fail-closed until its
    score thresholds are calibrated.
    """

    def __init__(
        self,
        base_retriever: RetrievalComponent,
        query_refiner: QueryRefiner,
        *,
        max_refinements: int = MAX_REFINEMENT_QUERIES,
        candidate_k: int = 10,
        rank_constant: int = 60,
    ) -> None:
        if not 0 <= max_refinements <= MAX_REFINEMENT_QUERIES:
            raise ValueError(
                f"max_refinements must be between 0 and {MAX_REFINEMENT_QUERIES}"
            )
        if not 1 <= candidate_k <= 50:
            raise ValueError("candidate_k must be between 1 and 50")
        if rank_constant < 0:
            raise ValueError("rank_constant cannot be negative")

        self.base_retriever = base_retriever
        self.query_refiner = query_refiner
        self.max_refinements = max_refinements
        self.candidate_k = candidate_k
        self.rank_constant = rank_constant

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
        """Retrieve once, refine at most twice, and fuse the resulting rankings."""

        # An explicit empty authorization scope must fail closed before either
        # retrieval or an LLM query-refinement request can run.
        if request.document_ids == [] or request.file_types == []:
            return RetrievalResponse(query=request.query, result_count=0, results=[])

        candidate_limit = max(self.candidate_k, request.top_k)
        candidate_request = request.model_copy(update={"top_k": candidate_limit})
        initial = self.base_retriever.retrieve(candidate_request)

        if self.max_refinements == 0:
            return self._original_results(request, initial)

        raw_refinement = self.query_refiner.refine(
            request.query,
            initial,
            max_queries=self.max_refinements,
        )
        refinement = (
            raw_refinement
            if isinstance(raw_refinement, QueryRefinementResult)
            else QueryRefinementResult.model_validate(raw_refinement)
        )
        if len(refinement.queries) > self.max_refinements:
            raise ValueError(
                "Query refiner exceeded the configured max_refinements budget"
            )

        original_key = request.query.casefold()
        refined_queries = [
            query
            for query in refinement.queries
            if query.casefold() != original_key
        ]
        if not refined_queries:
            return self._original_results(request, initial)

        rankings = [initial.results]
        for refined_query in refined_queries:
            # model_copy preserves document_ids, file_types, score_threshold,
            # and all other request policy; only query text changes.
            refined_request = candidate_request.model_copy(
                update={"query": refined_query}
            )
            refined_response = self.base_retriever.retrieve(refined_request)
            rankings.append(refined_response.results)

        hits = reciprocal_rank_fusion(
            rankings,
            limit=request.top_k,
            rank_constant=self.rank_constant,
        )
        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )

    @staticmethod
    def _original_results(
        request: RetrievalRequest,
        response: RetrievalResponse,
    ) -> RetrievalResponse:
        """Return the baseline ranking without changing its score semantics."""

        hits = [
            hit.model_copy(update={"rank": rank})
            for rank, hit in enumerate(response.results[: request.top_k], start=1)
        ]
        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )
