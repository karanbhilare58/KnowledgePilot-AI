"""Data contract for chunks emitted from source documents."""

from typing import Any

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A retrievable text segment with source provenance."""

    chunk_id: str
    document_id: str
    chunk_index: int = Field(ge=0)
    filename: str
    file_type: str
    content: str
    tenant_id: str | None = Field(default=None, min_length=1)
    owner_id: str | None = Field(default=None, min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    token_count: int = Field(ge=1)
    tokenizer: str
    metadata: dict[str, Any] = Field(default_factory=dict)