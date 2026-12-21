import pytest

from backend.retrieval import CachedQueryEncoder


class FakeEncoder:
    model_name = "fake-embedding-model"
    query_instruction = "query: "
    max_query_tokens = 512

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        self.calls.append(list(queries))
        return [[float(len(query)), float(index)] for index, query in enumerate(queries)]

    @staticmethod
    def count_query_tokens(query: str) -> int:
        return len(("query: " + query).split())


def test_cache_encodes_unique_misses_and_reuses_vectors():
    encoder = FakeEncoder()
    cached = CachedQueryEncoder(encoder, max_entries=4)

    first = cached.embed_queries(["first query", "second query", "first query"])
    second = cached.embed_queries(["first query"])

    assert encoder.calls == [["first query", "second query"]]
    assert first[0] == first[2] == second[0]
    assert cached.cache_info() == {
        "hits": 2,
        "misses": 2,
        "entries": 2,
        "max_entries": 4,
    }


def test_cache_forwards_the_wrapped_encoder_query_token_budget():
    cached = CachedQueryEncoder(FakeEncoder())

    assert cached.max_query_tokens == 512
    assert cached.count_query_tokens("find relevant documents") == 4


def test_cache_returns_copies_so_callers_cannot_mutate_cached_vectors():
    encoder = FakeEncoder()
    cached = CachedQueryEncoder(encoder)

    result = cached.embed_queries(["query"])
    result[0][0] = 999.0
    repeated = cached.embed_queries(["query"])

    assert repeated[0][0] == float(len("query"))
    assert len(encoder.calls) == 1


def test_cache_evicts_least_recently_used_entries():
    encoder = FakeEncoder()
    cached = CachedQueryEncoder(encoder, max_entries=2)

    cached.embed_queries(["one", "two"])
    cached.embed_queries(["one"])  # Move "one" to most recently used.
    cached.embed_queries(["three"])  # Evict "two".
    cached.embed_queries(["one"])
    cached.embed_queries(["two"])

    assert encoder.calls == [["one", "two"], ["three"], ["two"]]
    assert cached.cache_info()["entries"] == 2


def test_cache_validates_capacity_and_queries():
    with pytest.raises(ValueError, match="max_entries"):
        CachedQueryEncoder(FakeEncoder(), max_entries=0)

    cached = CachedQueryEncoder(FakeEncoder())
    with pytest.raises(ValueError, match="index 0"):
        cached.embed_queries(["   "])


def test_cache_empty_batch_does_not_call_encoder():
    encoder = FakeEncoder()
    cached = CachedQueryEncoder(encoder)

    assert cached.embed_queries([]) == []
    assert encoder.calls == []