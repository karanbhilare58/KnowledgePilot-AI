"""Dense retrieval orchestration over the embedding and Qdrant adapters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from qdrant_client import models

from backend.retrieval.schema import RetrievalHit, RetrievalRequest, RetrievalResponse


class QueryEncoder(Protocol):
    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Encode search queries using the selected embedding model."""


class DenseSearchStore(Protocol):
    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        query_filter: models.Filter | None = None,
        score_threshold: float | None = None,
    ) -> list[ScoredPayloadPoint]:
        """Search vectors and return scored points with their payloads."""


class ScoredPayloadPoint(Protocol):
    """Minimal shape of a vector-store search result."""

    @property
    def payload(self) -> dict[str, Any] | None:
        """Stored chunk payload."""

    @property
    def score(self) -> float:
        """Vector similarity score."""


class DenseRetriever:
    """Embed a query, apply metadata filters, and return ranked passages.

    This class deliberately does not call an LLM. Its output is evidence for
    a later generation stage, and can be reused by hybrid retrieval and
    reranking implementations.
    """

    def __init__(self, encoder: QueryEncoder, vector_store: DenseSearchStore) -> None:
        self.encoder = encoder
        self.vector_store = vector_store

    @property
    def max_query_tokens(self) -> int | None:
        """Return the encoder's query limit when it exposes one."""

        value = getattr(self.encoder, "max_query_tokens", None)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def count_query_tokens(self, query: str) -> int:
        """Count query tokens using the same encoder used for dense retrieval."""

        counter = getattr(self.encoder, "count_query_tokens", None)
        if not callable(counter):
            raise TypeError("The configured query encoder cannot count query tokens")
        return counter(query)

    @staticmethod
    def _build_filter(request: RetrievalRequest) -> models.Filter | None:
        conditions: list[models.FieldCondition] = []

        if request.document_ids is not None:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=request.document_ids),
                )
            )

        if request.tenant_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=request.tenant_id),
                )
            )

        if request.owner_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="owner_id",
                    match=models.MatchValue(value=request.owner_id),
                )
            )

        if request.file_types is not None:
            conditions.append(
                models.FieldCondition(
                    key="file_type",
                    match=models.MatchAny(any=request.file_types),
                )
            )

        return models.Filter(must=conditions) if conditions else None

    @staticmethod
    def _to_hit(rank: int, point: ScoredPayloadPoint) -> RetrievalHit:
        payload = point.payload or {}
        required = (
            "chunk_id",
            "document_id",
            "filename",
            "file_type",
            "text",
            "chunk_index",
            "start_char",
            "end_char",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(
                "Qdrant returned a chunk payload missing required fields: "
                + ", ".join(missing)
            )

        page_number = payload.get("page_number")
        filename = str(payload["filename"])
        citation = (
            f"{filename}, p. {page_number}"
            if page_number is not None
            else filename
        )

        return RetrievalHit(
            rank=rank,
            chunk_id=str(payload["chunk_id"]),
            document_id=str(payload["document_id"]),
            filename=filename,
            file_type=str(payload["file_type"]),
            text=str(payload["text"]),
            page_number=page_number,
            chunk_index=payload["chunk_index"],
            score=float(point.score),
            score_type="cosine",
            citation=citation,
            start_char=payload["start_char"],
            end_char=payload["end_char"],
            metadata=payload.get("metadata") or {},
        )

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Return top-k dense matches with source citations and provenance."""

        # An explicit empty authorization/filter allow-list must never become
        # an unfiltered search. Return before embedding or touching Qdrant.
        if request.document_ids == [] or request.file_types == []:
            return RetrievalResponse(
                query=request.query,
                result_count=0,
                results=[],
            )

        query_vectors = self.encoder.embed_queries([request.query])
        if len(query_vectors) != 1:
            raise RuntimeError(
                "Query encoder must return exactly one vector for one query"
            )

        points = self.vector_store.search(
            query_vectors[0],
            limit=request.top_k,
            query_filter=self._build_filter(request),
            score_threshold=request.score_threshold,
        )
        hits = [
            self._to_hit(rank, point)
            for rank, point in enumerate(points, start=1)
        ]
        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )