"""Qdrant adapter for provenance-aware chunk vectors."""

import json
import uuid
from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from backend.ingestion.chunking.schema import Chunk


class QdrantVectorStore:
    """Store and retrieve dense chunk vectors in a Qdrant collection.

    The supplied client may connect to a Qdrant server or use Qdrant's local
    embedded mode for development and tests.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        vector_size: int,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("collection_name cannot be empty")
        if vector_size <= 0:
            raise ValueError("vector_size must be greater than zero")

        self.client = client
        self.collection_name = collection_name
        self.vector_size = vector_size

    def ensure_collection(self) -> None:
        """Create the collection or validate its existing vector schema."""

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        collection = self.client.get_collection(self.collection_name)
        vectors_config = collection.config.params.vectors
        if not hasattr(vectors_config, "size"):
            raise ValueError(
                "The configured collection uses named or multiple vectors; "
                "this adapter expects one unnamed dense vector."
            )
        if vectors_config.size != self.vector_size:
            raise ValueError(
                f"Collection vector size is {vectors_config.size}, but the "
                f"embedding model produces {self.vector_size} dimensions. "
                "Use a new collection or migrate the existing vectors."
            )
        if vectors_config.distance != models.Distance.COSINE:
            raise ValueError("Collection distance must be cosine")

    @staticmethod
    def _point_id(chunk: Chunk) -> str:
        """Map the deterministic chunk hash to a Qdrant-compatible UUID."""

        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"knowledgepilot:{chunk.chunk_id}"))

    @staticmethod
    def _payload(chunk: Chunk) -> dict[str, Any]:
        payload = {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "filename": chunk.filename,
            "file_type": chunk.file_type,
            "text": chunk.content,
            "tenant_id": chunk.tenant_id,
            "owner_id": chunk.owner_id,
            "page_number": chunk.page_number,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "token_count": chunk.token_count,
            "tokenizer": chunk.tokenizer,
            "metadata": chunk.metadata,
        }
        try:
            json.dumps(payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Chunk {chunk.chunk_id} has non-JSON-serializable payload data"
            ) from exc
        return payload

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        """Insert or replace chunks using deterministic point IDs."""

        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have identical lengths")
        if not chunks:
            return

        points: list[models.PointStruct] = []
        for chunk, vector in zip(chunks, vectors):
            if len(vector) != self.vector_size:
                raise ValueError(
                    f"Vector for chunk {chunk.chunk_id} has dimension {len(vector)}; "
                    f"expected {self.vector_size}"
                )
            points.append(
                models.PointStruct(
                    id=self._point_id(chunk),
                    vector=list(vector),
                    payload=self._payload(chunk),
                )
            )

        self.ensure_collection()
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        query_filter: models.Filter | None = None,
        score_threshold: float | None = None,
    ) -> list[models.ScoredPoint]:
        """Return nearest chunks ranked by cosine similarity.

        ``score_threshold`` is a vector-store cutoff, not a calibrated
        probability that a result is relevant. Tune it against labeled queries.
        """

        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Query vector has dimension {len(query_vector)}; "
                f"expected {self.vector_size}"
            )
        if limit <= 0:
            raise ValueError("limit must be greater than zero")
        if score_threshold is not None and not -1.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be between -1 and 1")

        self.ensure_collection()
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return response.points

    def delete_by_document_id(
        self,
        document_id: str,
        *,
        tenant_id: str,
        owner_id: str,
    ) -> None:
        """Delete one owner's document chunks inside an explicit tenant scope.

        Tenant and owner values must come from the authenticated service layer,
        never from an untrusted client or document payload. Requiring both
        filters prevents a colliding document ID from deleting another owner's
        or tenant's points.
        """

        for field_name, value in (
            ("document_id", document_id),
            ("tenant_id", tenant_id),
            ("owner_id", owner_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} cannot be empty")
        if not self.client.collection_exists(self.collection_name):
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        ),
                        models.FieldCondition(
                            key="tenant_id",
                            match=models.MatchValue(value=tenant_id),
                        ),
                        models.FieldCondition(
                            key="owner_id",
                            match=models.MatchValue(value=owner_id),
                        ),
                    ]
                )
            ),
            wait=True,
        )
