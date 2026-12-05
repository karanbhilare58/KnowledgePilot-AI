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
        self._terms_by_chunk = tuple(
            self._tokenize(chunk.content) for chunk in self._chunks
        )
        self._frequencies = tuple(Counter(terms) for terms in self._terms_by_chunk)
        self._lengths = tuple(len(terms) for terms in self._terms_by_chunk)
        self._average_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )

        document_frequency: Counter[str] = Counter()
        for terms in self._terms_by_chunk:
            document_frequency.update(set(terms))
        self._document_frequency = document_frequency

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
        total_documents = len(self._chunks)
        matches: list[BM25Match] = []

        for index, chunk in enumerate(self._chunks):
            if allowed_documents is not None and chunk.document_id not in allowed_documents:
                continue
            if allowed_types is not None and chunk.file_type.casefold() not in allowed_types:
                continue

            frequencies = self._frequencies[index]
            document_length = self._lengths[index]
            score = 0.0

            for term, query_count in query_frequency.items():
                term_frequency = frequencies[term]
                if term_frequency == 0:
                    continue

                document_frequency = self._document_frequency[term]
                inverse_document_frequency = math.log(
                    1.0
                    + (total_documents - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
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
                score += query_count * term_score

            if score > 0.0:
                matches.append(BM25Match(chunk=chunk, score=score))

        matches.sort(key=lambda match: (-match.score, match.chunk.chunk_id))
        return matches[:top_k]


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
        )
        hits = [
            self._to_hit(rank, match) for rank, match in enumerate(matches, start=1)
        ]
        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )