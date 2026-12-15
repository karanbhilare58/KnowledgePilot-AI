"""In-process BM25 lexical retrieval over provenance-aware chunks.

This implementation is intentionally dependency-free and deterministic. It is
useful for local development and evaluation. A large multi-worker deployment
should move the lexical index to a persistent search backend or Qdrant sparse
vectors rather than rebuilding this in-memory index in every process.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from heapq import nsmallest

from backend.ingestion.chunking.schema import Chunk
from backend.ingestion.chunking.tokenizer import RegexTokenizer
from backend.retrieval.schema import RetrievalHit, RetrievalRequest, RetrievalResponse


@dataclass(frozen=True)
class BM25Match:
    """A chunk and its lexical BM25 score."""

    chunk: Chunk
    score: float


class BM25Index:
    """A compact Okapi BM25 index built from a fixed chunk collection."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")

        self._chunks = tuple(chunks)
        self.k1 = k1
        self.b = b
        self._tokenizer = RegexTokenizer()
        self._document_ids = tuple(chunk.document_id for chunk in self._chunks)
        self._file_types = tuple(chunk.file_type.casefold() for chunk in self._chunks)
        self._tenant_ids = tuple(chunk.tenant_id for chunk in self._chunks)
        self._owner_ids = tuple(chunk.owner_id for chunk in self._chunks)
        lengths: list[int] = []
        postings: dict[str, list[tuple[int, int]]] = {}
        for chunk_index, chunk in enumerate(self._chunks):
            terms = self._tokenize(chunk.content)
            lengths.append(len(terms))
            for term, frequency in Counter(terms).items():
                postings.setdefault(term, []).append((chunk_index, frequency))
        self._lengths = tuple(lengths)
        self._average_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )

        # Build an inverted index once. Search visits only chunks containing
        # at least one query term instead of scanning every chunk on every
        # request. This changes the query work from a full-corpus scan to the
        # postings lists for the query's terms.
        self._postings = postings
        total_documents = len(self._chunks)
        self._inverse_document_frequency = {
            term: math.log(
                1.0
                + (total_documents - len(term_postings) + 0.5)
                / (len(term_postings) + 0.5)
            )
            for term, term_postings in postings.items()
        }

    def _tokenize(self, text: str) -> list[str]:
        """Case-fold lexical terms while retaining technical identifiers."""

        return [
            token.text.casefold()
            for token in self._tokenizer.tokenize(text)
            if any(character.isalnum() or character == "_" for character in token.text)
        ]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
        file_types: Sequence[str] | None = None,
        tenant_id: str | None = None,
        owner_id: str | None = None,
    ) -> list[BM25Match]:
        """Return positive-scoring chunks in descending BM25 order.

        Documents with no lexical overlap are omitted instead of filling the
        result list with arbitrary zero-score passages.
        """

        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not self._chunks or self._average_length == 0.0:
            return []

        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        allowed_documents = set(document_ids) if document_ids is not None else None
        allowed_types = set(file_types) if file_types is not None else None
        query_frequency = Counter(query_terms)
        scores: dict[int, float] = {}

        for term, query_count in query_frequency.items():
            inverse_document_frequency = self._inverse_document_frequency.get(term)
            if inverse_document_frequency is None:
                continue

            for chunk_index, term_frequency in self._postings[term]:
                if (
                    allowed_documents is not None
                    and self._document_ids[chunk_index] not in allowed_documents
                ):
                    continue
                if (
                    allowed_types is not None
                    and self._file_types[chunk_index] not in allowed_types
                ):
                    continue
                if (
                    tenant_id is not None
                    and self._tenant_ids[chunk_index] != tenant_id
                ):
                    continue
                if owner_id is not None and self._owner_ids[chunk_index] != owner_id:
                    continue

                document_length = self._lengths[chunk_index]
                length_normalizer = self.k1 * (
                    1.0
                    - self.b
                    + self.b * document_length / self._average_length
                )
                term_score = inverse_document_frequency * (
                    term_frequency
                    * (self.k1 + 1.0)
                    / (term_frequency + length_normalizer)
                )
                scores[chunk_index] = scores.get(chunk_index, 0.0) + (
                    query_count * term_score
                )

        # Select only the requested number of results instead of sorting the
        # entire matching set. The chunk ID tie-breaker keeps output stable.
        ranked_indices = nsmallest(
            top_k,
            scores,
            key=lambda index: (-scores[index], self._chunks[index].chunk_id),
        )
        return [
            BM25Match(chunk=self._chunks[index], score=scores[index])
            for index in ranked_indices
        ]


class BM25Retriever:
    """Adapt the BM25 index to the shared citation-ready response contract."""

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75):
        self.index = BM25Index(chunks, k1=k1, b=b)

    @staticmethod
    def _to_hit(rank: int, match: BM25Match) -> RetrievalHit:
        chunk = match.chunk
        citation = (
            f"{chunk.filename}, p. {chunk.page_number}"
            if chunk.page_number is not None
            else chunk.filename
        )
        return RetrievalHit(
            rank=rank,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            file_type=chunk.file_type,
            text=chunk.content,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            score=match.score,
            score_type="bm25",
            citation=citation,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            metadata=chunk.metadata.copy(),
        )

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Return lexical matches using the shared retrieval request fields."""

        if request.document_ids == [] or request.file_types == []:
            return RetrievalResponse(query=request.query, result_count=0, results=[])

        matches = self.index.search(
            request.query,
            top_k=request.top_k,
            document_ids=request.document_ids,
            file_types=request.file_types,
            tenant_id=request.tenant_id,
            owner_id=request.owner_id,
        )
        hits = [
            self._to_hit(rank, match) for rank, match in enumerate(matches, start=1)
        ]
        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )