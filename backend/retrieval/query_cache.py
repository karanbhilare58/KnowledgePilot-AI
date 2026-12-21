"""Bounded in-memory cache for deterministic query embeddings."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from threading import RLock
from typing import Protocol


class QueryEncoder(Protocol):
    model_name: str
    query_instruction: str | None

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Encode query strings as dense vectors."""


class CachedQueryEncoder:
    """Wrap an encoder with a bounded LRU cache for repeated query strings.

    Only a SHA-256 cache key and the resulting vector are retained; the raw
    query text is not stored in the cache. Entries are process-local and are
    never written to disk. Retrieval and authorization still execute on every
    request, so caching an embedding cannot bypass document filters.
    """

    def __init__(self, encoder: QueryEncoder, *, max_entries: int = 256) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be greater than zero")
        self.encoder = encoder
        self.max_entries = max_entries
        self._namespace = "\0".join(
            [
                getattr(encoder, "model_name", type(encoder).__qualname__),
                getattr(encoder, "query_instruction", None) or "",
            ]
        )
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._lock = RLock()
        self.hits = 0
        self.misses = 0

    def _key(self, query: str) -> str:
        value = f"{self._namespace}\0{query}".encode()
        return hashlib.sha256(value).hexdigest()

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Return cached vectors where possible and batch-encode cache misses."""

        if not queries:
            return []

        results: list[list[float] | None] = [None] * len(queries)
        missing: dict[str, tuple[str, list[int]]] = {}

        for index, query in enumerate(queries):
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"Query at index {index} is empty or not a string")
            key = self._key(query)
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.hits += 1
                    results[index] = list(cached)
                    continue

            if key in missing:
                missing[key][1].append(index)
                with self._lock:
                    self.hits += 1
            else:
                missing[key] = (query, [index])
                with self._lock:
                    self.misses += 1

        if missing:
            keys = list(missing)
            unique_queries = [missing[key][0] for key in keys]
            vectors = self.encoder.embed_queries(unique_queries)
            if len(vectors) != len(keys):
                raise RuntimeError(
                    "Underlying query encoder returned an unexpected number of vectors"
                )

            for key, vector in zip(keys, vectors):
                immutable_vector = tuple(float(value) for value in vector)
                with self._lock:
                    self._cache[key] = immutable_vector
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.max_entries:
                        self._cache.popitem(last=False)
                for index in missing[key][1]:
                    results[index] = list(immutable_vector)

        if any(vector is None for vector in results):
            raise RuntimeError("Query embedding cache did not fill every result slot")
        return [vector for vector in results if vector is not None]

    @property
    def max_query_tokens(self) -> int | None:
        """Expose the wrapped model's query-token budget when available."""

        value = getattr(self.encoder, "max_query_tokens", None)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def count_query_tokens(self, query: str) -> int:
        """Delegate exact query-token counting to the wrapped encoder."""

        counter = getattr(self.encoder, "count_query_tokens", None)
        if not callable(counter):
            raise TypeError("The wrapped query encoder cannot count query tokens")
        return counter(query)

    def cache_info(self) -> dict[str, int]:
        """Return a thread-safe snapshot of cache counters and capacity."""

        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "entries": len(self._cache),
                "max_entries": self.max_entries,
            }