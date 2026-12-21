import pytest

from backend.retrieval import (
    QueryRefinementResult,
    QueryRefinementRetriever,
    RetrievalHit,
    RetrievalRequest,
    RetrievalResponse,
)


class RecordingRetriever:
    max_query_tokens = 256

    def __init__(self, results_by_query: dict[str, list[str]]) -> None:
        self.results_by_query = results_by_query
        self.requests: list[RetrievalRequest] = []

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.requests.append(request)
        hits = [
            make_hit(chunk_id, rank)
            for rank, chunk_id in enumerate(
                self.results_by_query.get(request.query, [])[: request.top_k],
                start=1,
            )
        ]
        return RetrievalResponse(
            query=request.query,
            result_count=len(hits),
            results=hits,
        )

    @staticmethod
    def count_query_tokens(query: str) -> int:
        return len(query.split())


class FakeQueryRefiner:
    def __init__(self, queries: list[str]) -> None:
        self.queries = queries
        self.calls: list[tuple[str, RetrievalResponse, int]] = []

    def refine(
        self,
        query: str,
        initial_results: RetrievalResponse,
        *,
        max_queries: int,
    ) -> QueryRefinementResult:
        self.calls.append((query, initial_results, max_queries))
        return QueryRefinementResult(queries=self.queries)


def make_hit(chunk_id: str, rank: int) -> RetrievalHit:
    text = f"Passage text for {chunk_id}"
    return RetrievalHit(
        rank=rank,
        chunk_id=chunk_id,
        document_id="doc-1",
        filename=f"{chunk_id}.pdf",
        file_type="pdf",
        text=text,
        page_number=rank,
        chunk_index=rank - 1,
        score=0.8,
        score_type="cosine",
        citation=f"{chunk_id}.pdf, p. {rank}",
        start_char=0,
        end_char=len(text),
    )


def test_refinement_runs_at_most_two_alternatives_and_fuses_rankings():
    base = RecordingRetriever(
        {
            "original question": ["a", "b"],
            "alternative one": ["b", "c"],
            "alternative two": ["c", "d"],
        }
    )
    refiner = FakeQueryRefiner(["alternative one", "alternative two"])
    retriever = QueryRefinementRetriever(base, refiner, candidate_k=4)

    assert retriever.max_query_tokens == 256
    assert retriever.count_query_tokens("refined query terms") == 3

    response = retriever.retrieve(
        RetrievalRequest(query="original question", top_k=4)
    )

    assert [request.query for request in base.requests] == [
        "original question",
        "alternative one",
        "alternative two",
    ]
    assert len(refiner.calls) == 1
    assert refiner.calls[0][2] == 2
    assert response.query == "original question"
    assert [hit.chunk_id for hit in response.results] == ["b", "c", "a", "d"]
    assert all(hit.score_type == "rrf" for hit in response.results)
    assert [hit.rank for hit in response.results] == [1, 2, 3, 4]


def test_refinement_preserves_authorization_filters_and_score_threshold():
    base = RecordingRetriever(
        {
            "original": ["a"],
            "alternate-a": ["b"],
            "alternate-b": ["c"],
        }
    )
    refiner = FakeQueryRefiner(["alternate-a", "alternate-b"])
    retriever = QueryRefinementRetriever(base, refiner, candidate_k=7)
    request = RetrievalRequest(
        query="original",
        top_k=3,
        document_ids=["doc-1"],
        file_types=["PDF"],
        score_threshold=0.42,
        tenant_id="tenant-a",
        owner_id="user-1",
    )

    retriever.retrieve(request)

    assert len(base.requests) == 3
    for subrequest in base.requests:
        assert subrequest.top_k == 7
        assert subrequest.document_ids == ["doc-1"]
        assert subrequest.file_types == ["pdf"]
        assert subrequest.score_threshold == pytest.approx(0.42)
        assert subrequest.tenant_id == "tenant-a"
        assert subrequest.owner_id == "user-1"


@pytest.mark.parametrize(
    "filters",
    [{"document_ids": []}, {"file_types": []}],
)
def test_empty_authorization_scope_fails_closed_before_refinement(filters):
    base = RecordingRetriever({"original": ["a"]})
    refiner = FakeQueryRefiner(["alternative"])
    retriever = QueryRefinementRetriever(base, refiner)

    response = retriever.retrieve(RetrievalRequest(query="original", **filters))

    assert response.results == []
    assert base.requests == []
    assert refiner.calls == []


def test_zero_refinements_returns_baseline_without_calling_refiner():
    base = RecordingRetriever({"original": ["a", "b", "c"]})
    refiner = FakeQueryRefiner(["must-not-run"])
    retriever = QueryRefinementRetriever(base, refiner, max_refinements=0)

    response = retriever.retrieve(RetrievalRequest(query="original", top_k=2))

    assert [hit.chunk_id for hit in response.results] == ["a", "b"]
    assert [hit.score_type for hit in response.results] == ["cosine", "cosine"]
    assert refiner.calls == []
    assert len(base.requests) == 1


def test_refinement_can_recover_when_initial_search_returns_no_hits():
    base = RecordingRetriever({"original": [], "alternate": ["recovered"]})
    refiner = FakeQueryRefiner(["alternate"])
    retriever = QueryRefinementRetriever(base, refiner)

    response = retriever.retrieve(RetrievalRequest(query="original"))

    assert [hit.chunk_id for hit in response.results] == ["recovered"]
    assert response.results[0].score_type == "rrf"
    assert len(refiner.calls) == 1


def test_original_and_duplicate_alternatives_are_not_retried():
    base = RecordingRetriever({"Original": ["a"], "different wording": ["b"]})
    refiner = FakeQueryRefiner(
        [" original ", "different wording", "DIFFERENT WORDING"]
    )
    retriever = QueryRefinementRetriever(base, refiner)

    response = retriever.retrieve(RetrievalRequest(query="Original", top_k=2))

    assert [request.query for request in base.requests] == [
        "Original",
        "different wording",
    ]
    assert len(response.results) == 2


def test_refiner_cannot_exceed_configured_budget():
    base = RecordingRetriever({"original": ["a"]})
    refiner = FakeQueryRefiner(["one", "two"])
    retriever = QueryRefinementRetriever(base, refiner, max_refinements=1)

    with pytest.raises(ValueError, match="exceeded"):
        retriever.retrieve(RetrievalRequest(query="original"))


def test_refinement_limits_are_validated():
    base = RecordingRetriever({})
    refiner = FakeQueryRefiner([])
    with pytest.raises(ValueError, match="max_refinements"):
        QueryRefinementRetriever(base, refiner, max_refinements=3)
    with pytest.raises(ValueError, match="candidate_k"):
        QueryRefinementRetriever(base, refiner, candidate_k=51)


def test_query_refinement_result_rejects_empty_queries_and_deduplicates():
    result = QueryRefinementResult(
        queries=[" first alternative ", "FIRST ALTERNATIVE", "second alternative"]
    )
    assert result.queries == ["first alternative", "second alternative"]
    with pytest.raises(ValueError, match="cannot be empty"):
        QueryRefinementResult(queries=["   "])
    with pytest.raises(ValueError):
        QueryRefinementResult(queries=["one", "two", "three"])
    with pytest.raises(ValueError):
        QueryRefinementResult.model_validate({})
