"""Batch chunk embeddings into a vector-store adapter."""

from collections.abc import Sequence
from typing import Protocol

from backend.ingestion.chunking.schema import Chunk


class DocumentEncoder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode document texts to dense vectors."""


class ChunkVectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Insert or update chunk vectors and their payloads."""


def embed_and_upsert_chunks(
    chunks: Sequence[Chunk],
    encoder: DocumentEncoder,
    vector_store: ChunkVectorStore,
    batch_size: int = 32,
) -> int:
    """Embed chunks in batches and write them to a vector store.

    Returns the number of chunks successfully submitted to the store.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    submitted = 0
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset : offset + batch_size]
        vectors = encoder.embed_documents([chunk.content for chunk in batch])
        if len(vectors) != len(batch):
            raise RuntimeError(
                "Embedding encoder returned a different number of vectors "
                "than input chunks"
            )
        vector_store.upsert(batch, vectors)
        submitted += len(batch)

    return submitted