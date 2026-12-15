"""Validated request and response contracts for retrieval."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class RetrievalRequest(BaseModel):
    """A search request after the API layer has applied authorization.

    ``document_ids`` should be a server-generated allow-list for the current
    user or tenant, never a list trusted directly from a browser request.
    ``None`` means no document restriction was supplied; an empty list means
    that the caller is authorized to search no documents and therefore fails
    closed with no results.
    """

    query: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=50)
    # These security filters are set by the trusted API/service boundary.
    # Public request DTOs must not expose them as client-controlled fields.
    tenant_id: str | None = Field(default=None, min_length=1)
    owner_id: str | None = Field(default=None, min_length=1)
    document_ids: list[str] | None = Field(default=None, max_length=1_000)
    file_types: list[str] | None = Field(default=None, max_length=20)
    score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description=(
            "Dense cosine-score cutoff only. BM25 does not use this value; "
            "hybrid retrieval applies it only to the dense candidate branch."
        ),
    )

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query cannot contain only whitespace")
        return value

    @field_validator("document_ids")
    @classmethod
    def normalize_document_ids(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("document_ids cannot contain empty values")
        return list(dict.fromkeys(normalized))

    @field_validator("file_types")
    @classmethod
    def normalize_file_types(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        normalized = [value.strip().lower().lstrip(".") for value in values]
        if any(not value for value in normalized):
            raise ValueError("file_types cannot contain empty values")
        return list(dict.fromkeys(normalized))


class RetrievalHit(BaseModel):
    """One retrieved passage with its original source location."""

    rank: int = Field(ge=1)
    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    text: str
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    score: float
    score_type: Literal["cosine", "bm25", "rrf", "reranker"] = "cosine"
    retrieval_score: float | None = Field(
        default=None,
        description=(
            "Score assigned by the retrieval/fusion stage before reranking. "
            "Preserved when score contains the cross-encoder relevance score."
        ),
    )
    retrieval_rank: int | None = Field(
        default=None,
        ge=1,
        description="Original rank from the retrieval/fusion stage before reranking.",
    )
    citation: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResponse(BaseModel):
    """Ranked retrieval results; answer generation is a separate stage."""

    query: str
    result_count: int = Field(ge=0)
    results: list[RetrievalHit]