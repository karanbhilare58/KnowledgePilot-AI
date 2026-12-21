import sys
import types

import pytest

from backend.retrieval import (
    BGEReranker,
    FlashRankReranker,
    RerankingRetriever,
    RetrievalHit,
    RetrievalRequest,
    RetrievalResponse,
)


def make_hit(chunk_id: str, rank: int, score: float) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        chunk_id=chunk_id,
        document_id="doc-1",
        filename=f"{chunk_id}.pdf",
        file_type="pdf",
        text=f"Passage contents for {chunk_id}",
        page_number=rank,
        chunk_index=rank - 1,
        score=score,
        score_type="rrf",
        citation=f"{chunk_id}.pdf, p. {rank}",
        start_char=0,
        end_char=20,
    )


class RecordingBaseRetriever:
    max_query_tokens = 256

    def __init__(self, hits: list[RetrievalHit]) -> None:
        self.hits = hits
        self.requests: list[RetrievalRequest] = []

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.requests.append(request)
        candidates = [
            hit.model_copy(update={"rank": rank})
            for rank, hit in enumerate(self.hits[: request.top_k], start=1)
        ]
        return RetrievalResponse(
            query=request.query,
            result_count=len(candidates),
            results=candidates,
        )

    @staticmethod
    def count_query_tokens(query: str) -> int:
        return len(query.split())


class FakeScorer:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, passages))
        return self.scores


def test_reranking_changes_order_and_preserves_original_retrieval_score():
    base = RecordingBaseRetriever(
        [make_hit("chunk-a", 1, 0.04), make_hit("chunk-b", 2, 0.03)]
    )
    scorer = FakeScorer([0.1, 0.9])
    retriever = RerankingRetriever(base, scorer, candidate_k=10)

    assert retriever.max_query_tokens == 256
    assert retriever.count_query_tokens("rerank this query") == 3

    response = retriever.retrieve(
        RetrievalRequest(
            query="What does this passage explain?",
            top_k=1,
            tenant_id="tenant-a",
            owner_id="user-1",
        )
    )

    assert response.result_count == 1
    hit = response.results[0]
    assert hit.chunk_id == "chunk-b"
    assert hit.rank == 1
    assert hit.score == pytest.approx(0.9)
    assert hit.score_type == "reranker"
    assert hit.retrieval_score == pytest.approx(0.03)
    assert hit.retrieval_rank == 2
    assert base.requests[0].top_k == 10
    assert base.requests[0].tenant_id == "tenant-a"
    assert base.requests[0].owner_id == "user-1"
    assert scorer.calls[0][0] == "What does this passage explain?"


def test_reranker_receives_all_candidates_before_final_top_k():
    hits = [make_hit(f"chunk-{index}", index + 1, 0.01) for index in range(5)]
    base = RecordingBaseRetriever(hits)
    scorer = FakeScorer([0.3, 0.2, 0.9, 0.1, 0.4])
    retriever = RerankingRetriever(base, scorer, candidate_k=5)

    response = retriever.retrieve(RetrievalRequest(query="question", top_k=2))

    assert len(scorer.calls[0][1]) == 5
    assert [hit.chunk_id for hit in response.results] == ["chunk-2", "chunk-4"]


def test_reranking_empty_authorization_allow_list_fails_closed():
    base = RecordingBaseRetriever([make_hit("chunk-a", 1, 0.04)])
    scorer = FakeScorer([0.8])
    retriever = RerankingRetriever(base, scorer)

    response = retriever.retrieve(
        RetrievalRequest(query="question", document_ids=[])
    )

    assert response.results == []
    assert base.requests == []
    assert scorer.calls == []


def test_reranking_empty_candidates_do_not_call_scorer():
    base = RecordingBaseRetriever([])
    scorer = FakeScorer([])
    retriever = RerankingRetriever(base, scorer)

    response = retriever.retrieve(RetrievalRequest(query="question"))

    assert response.results == []
    assert scorer.calls == []


def test_reranking_rejects_wrong_score_count_and_non_finite_scores():
    base = RecordingBaseRetriever(
        [make_hit("chunk-a", 1, 0.04), make_hit("chunk-b", 2, 0.03)]
    )

    with pytest.raises(RuntimeError, match="one score per candidate"):
        RerankingRetriever(base, FakeScorer([0.5])).retrieve(
            RetrievalRequest(query="question")
        )

    with pytest.raises(RuntimeError, match="non-finite"):
        RerankingRetriever(base, FakeScorer([0.5, float("nan")])).retrieve(
            RetrievalRequest(query="question")
        )


def test_reranking_rejects_invalid_candidate_pool():
    with pytest.raises(ValueError, match="candidate_k"):
        RerankingRetriever(RecordingBaseRetriever([]), FakeScorer([]), candidate_k=0)


def test_flashrank_adapter_maps_sorted_results_to_original_candidate_order(monkeypatch):
    captured: dict[str, object] = {}

    class FakeRerankRequest:
        def __init__(self, query: str, passages: list[dict[str, object]]) -> None:
            self.query = query
            self.passages = passages
            captured["query"] = query
            captured["passages"] = passages

    class FakeRanker:
        def rerank(self, request: FakeRerankRequest) -> list[dict[str, object]]:
            assert request.query == "find the relevant passage"
            return [
                {"id": 1, "score": 0.95},
                {"id": 0, "score": 0.2},
            ]

    fake_module = types.ModuleType("flashrank")
    fake_module.RerankRequest = FakeRerankRequest
    monkeypatch.setitem(sys.modules, "flashrank", fake_module)

    reranker = FlashRankReranker(ranker=FakeRanker())
    scores = reranker.score(
        "find the relevant passage",
        ["first passage", "second passage"],
    )

    assert scores == [0.2, 0.95]
    assert captured["passages"] == [
        {"id": 0, "text": "first passage", "meta": {"candidate_index": 0}},
        {"id": 1, "text": "second passage", "meta": {"candidate_index": 1}},
    ]


def test_flashrank_adapter_rejects_missing_duplicate_or_invalid_ids(monkeypatch):
    class FakeRerankRequest:
        def __init__(self, query: str, passages: list[dict[str, object]]) -> None:
            self.query = query
            self.passages = passages

    class FakeRanker:
        def __init__(self) -> None:
            self.results: list[dict[str, object]] = []

        def rerank(self, request: FakeRerankRequest) -> list[dict[str, object]]:
            return self.results

    fake_module = types.ModuleType("flashrank")
    fake_module.RerankRequest = FakeRerankRequest
    monkeypatch.setitem(sys.modules, "flashrank", fake_module)

    ranker = FakeRanker()
    reranker = FlashRankReranker(ranker=ranker)
    ranker.results = [{"id": 0, "score": 0.5}]
    with pytest.raises(RuntimeError, match="every candidate"):
        reranker.score("query", ["one", "two"])

    ranker.results = [{"id": 0, "score": 0.5}, {"id": 0, "score": 0.4}]
    with pytest.raises(RuntimeError, match="twice"):
        reranker.score("query", ["one", "two"])

    ranker.results = [{"id": 7, "score": 0.5}]
    with pytest.raises(RuntimeError, match="unknown candidate"):
        reranker.score("query", ["one"])


def test_bge_reranker_scores_pairs_in_batches_and_preserves_input_order():
    import torch

    class FakeTokenizer:
        def __init__(self) -> None:
            self.calls: list[tuple[list[list[str]], dict[str, object]]] = []

        def __call__(self, pairs, **kwargs):
            self.calls.append((pairs, kwargs))
            return {
                "input_ids": torch.ones((len(pairs), 4), dtype=torch.long),
                "attention_mask": torch.ones((len(pairs), 4), dtype=torch.long),
            }

    class FakeOutput:
        def __init__(self, logits):
            self.logits = logits

    class FakeModel:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []
            self.eval_called = False

        def to(self, device: str):
            assert device == "cpu"
            return self

        def eval(self):
            self.eval_called = True
            return self

        def __call__(self, input_ids, attention_mask, return_dict: bool):
            self.batch_sizes.append(input_ids.shape[0])
            return FakeOutput(torch.arange(input_ids.shape[0], dtype=torch.float32).view(-1, 1))

    tokenizer = FakeTokenizer()
    model = FakeModel()
    reranker = BGEReranker(
        tokenizer=tokenizer,
        model=model,
        batch_size=2,
        max_length=128,
    )

    scores = reranker.score("technical question", ["passage one", "passage two", "passage three"])

    assert scores == [0.0, 1.0, 0.0]
    assert model.eval_called is True
    assert model.batch_sizes == [2, 1]
    assert tokenizer.calls[0][1]["max_length"] == 128
    assert tokenizer.calls[0][0][0] == ["technical question", "passage one"]


def test_bge_reranker_rejects_invalid_configuration_and_empty_values():
    with pytest.raises(ValueError, match="tokenizer and model"):
        BGEReranker(tokenizer=object())

    class FakeModel:
        def to(self, device: str):
            return self

        def eval(self):
            return self

    class FakeTokenizer:
        pass

    reranker = BGEReranker(tokenizer=FakeTokenizer(), model=FakeModel())
    with pytest.raises(ValueError, match="query"):
        reranker.score("   ", ["passage"])
    with pytest.raises(ValueError, match="passages"):
        reranker.score("question", ["  "])