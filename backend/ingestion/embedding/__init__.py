"""Embedding model adapters and indexing pipeline."""

from backend.ingestion.embedding.encoder import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
)
from backend.ingestion.embedding.pipeline import embed_and_upsert_chunks

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_QUERY_INSTRUCTION",
    "SentenceTransformerEncoder",
    "embed_and_upsert_chunks",
]