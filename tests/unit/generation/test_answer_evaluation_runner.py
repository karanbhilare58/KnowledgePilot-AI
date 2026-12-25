from types import SimpleNamespace

import pytest

from backend.retrieval.schema import RetrievalRequest
from experiments.generation import run_answer_evaluation as evaluation
from experiments.retrieval.evaluation_metrics import GoldEvidenceSpan


def make_query(query_id: str, answerable: bool) -> dict:
    return {
        "id": query_id,
        "query": f"Question {query_id}?",
        "query_type": "fact_lookup",
        "answerable": answerable,
    }


def test_select_balanced_queries_keeps_both_labels_and_stable_order():
    queries = [
        make_query("p1", True),
        make_query("p2", True),
        make_query("p3", True),
        make_query("n1", False),
        make_query("n2", False),
    ]

    selected = evaluation.select_balanced_queries(queries, 4)

    assert [item["id"] for item in selected] == ["p1", "n1", "p2", "n2"]
    assert sum(item["answerable"] for item in selected) == 2
    assert sum(not item["answerable"] for item in selected) == 2


def test_select_balanced_queries_rejects_samples_that_omit_a_label():
    with pytest.raises(ValueError, match="at least 2"):
        evaluation.select_balanced_queries([make_query("p1", True)], 1)


def test_checkpoint_round_trip_preserves_rows_and_validates_configuration(tmp_path):
    checkpoint = tmp_path / "answer-eval.checkpoint.json"
    config = {"fold_id": "fold_a", "query_ids": ["Q1", "Q2"]}
    rows = [{"id": "Q1", "outcome": "answered"}]

    evaluation.save_checkpoint(checkpoint, config=config, rows=rows)

    assert evaluation.load_checkpoint(checkpoint, config=config) == {"Q1": rows[0]}
    with pytest.raises(ValueError, match="does not match"):
        evaluation.load_checkpoint(
            checkpoint,
            config={"fold_id": "fold_b", "query_ids": ["Q1", "Q2"]},
        )


def test_checkpoint_rejects_duplicate_or_unexpected_query_ids(tmp_path):
    checkpoint = tmp_path / "answer-eval.checkpoint.json"
    config = {"fold_id": "fold_a", "query_ids": ["Q1"]}
    evaluation.save_checkpoint(
        checkpoint,
        config=config,
        rows=[{"id": "Q1"}, {"id": "Q1"}],
    )

    with pytest.raises(ValueError, match="duplicate query id"):
        evaluation.load_checkpoint(checkpoint, config=config)


def test_answerability_metrics_separates_errors_from_decisions():
    rows = [
        {"answerable": True, "outcome": "answered"},
        {"answerable": True, "outcome": "abstained"},
        {"answerable": True, "outcome": "error"},
        {"answerable": False, "outcome": "answered"},
        {"answerable": False, "outcome": "abstained"},
    ]

    result = evaluation.answerability_metrics(rows)

    assert result["confusion_matrix"] == {
        "expected_answerable": {"answered": 1, "abstained": 1, "error": 1},
        "expected_unanswerable": {"answered": 1, "abstained": 1, "error": 0},
    }
    assert result["accuracy_on_successful_decisions"] == 0.5
    assert result["balanced_accuracy_on_successful_decisions"] == 0.5
    assert result["success_rate"] == 0.8
    assert result["false_acceptance_rate"] == 0.5
    assert result["false_abstention_rate_including_errors"] == pytest.approx(2 / 3)


def test_citation_metrics_scores_source_and_offset_coverage():
    rows = [
        {
            "id": "answerable",
            "answerable": True,
            "final_cited_evidence_ids": ["gold", "wrong_source"],
        },
        {
            "id": "unanswerable",
            "answerable": False,
            "final_cited_evidence_ids": ["unanswerable_citation"],
        },
    ]
    evidence = {
        "answerable": [GoldEvidenceSpan("guide.md", 10, 20, 3)],
        "unanswerable": [],
    }
    chunks = {
        "gold": SimpleNamespace(
            metadata={"source_path": "guide.md"},
            start_char=5,
            end_char=25,
        ),
        "wrong_source": SimpleNamespace(
            metadata={"source_path": "other.md"},
            start_char=5,
            end_char=25,
        ),
    }

    result = evaluation.citation_metrics(rows, evidence, chunks)

    assert result["all_query_citation_precision"] == pytest.approx(1 / 3)
    assert result["answerable_query_citation_precision"] == 0.5
    assert result["answerable_query_citation_recall"] == 1.0
    assert result["unanswerable_citation_count"] == 1
    assert result["unanswerable_query_citation_rate"] == 1.0


def test_semantic_verification_metrics_are_reported_as_verdict_shares():
    result = evaluation.semantic_verification_metrics(
        [
            {"semantic_verdicts": ["supported", "supported", "insufficient"]},
            {"semantic_verdicts": ["contradicted"]},
        ]
    )

    assert result["claim_count"] == 4
    assert result["supported"] == 2
    assert result["contradicted"] == 1
    assert result["insufficient"] == 1
    assert result["supported_share"] == 0.5
    assert result["non_supported_share"] == 0.5


def test_timed_retriever_clears_stale_response_before_a_failed_request():
    class FailingRetriever:
        def retrieve(self, request):
            raise RuntimeError("retrieval failed")

    timed = evaluation.TimedRetriever(FailingRetriever())
    timed.last_response = SimpleNamespace(results=[object()])

    with pytest.raises(RuntimeError, match="retrieval failed"):
        timed.retrieve(RetrievalRequest(query="failed request", top_k=1))

    assert timed.last_response is None
    assert timed.events[-1]["error_type"] == "RuntimeError"


def test_run_test_queries_passes_cli_completion_limit_to_generation_service(monkeypatch):
    captured: dict[str, object] = {}

    class StubRetriever:
        def retrieve(self, request):
            return SimpleNamespace(results=[])

    class StubAnswerGenerationService:
        def __init__(self, retriever, provider, **kwargs):
            self.retriever = retriever
            captured.update(kwargs)

        def answer(self, request):
            retrieval = self.retriever.retrieve(request)
            return SimpleNamespace(
                retrieval=retrieval,
                evidence_decision=SimpleNamespace(
                    status="insufficient",
                    reason="no_candidates",
                    top_score=None,
                ),
                answer=SimpleNamespace(
                    status="abstained",
                    claims=[],
                    abstention_reason="No candidates.",
                ),
                citation_validation=None,
                semantic_verification=None,
            )

    monkeypatch.setattr(
        evaluation,
        "AnswerGenerationService",
        StubAnswerGenerationService,
    )
    answer_provider = evaluation.TimedProvider(SimpleNamespace())
    verifier_provider = SimpleNamespace(events=[])
    timed_verifier = evaluation.TimedClaimVerifier(
        SimpleNamespace(provider=verifier_provider)
    )
    completed_rows = []

    rows = evaluation.run_test_queries(
        [make_query("Q1", False)],
        retriever=StubRetriever(),
        gate=object(),
        answer_provider=answer_provider,
        verifier=timed_verifier,
        evidence_by_query={"Q1": []},
        max_completion_tokens=321,
        max_context_characters=8_765,
        on_query_complete=completed_rows.append,
    )

    assert captured["max_completion_tokens"] == 321
    assert captured["max_characters"] == 8_765
    assert rows[0]["outcome"] == "abstained"
    assert rows[0]["error_type"] is None
    assert completed_rows == rows


def test_run_test_queries_retains_gate_decision_after_post_retrieval_error(
    monkeypatch,
):
    retrieval_response = SimpleNamespace(results=[], result_count=0)
    gate_decision = SimpleNamespace(
        status="insufficient",
        reason="no_candidates",
        top_score=None,
    )

    class StubRetriever:
        def retrieve(self, request):
            return retrieval_response

    class StubGate:
        def evaluate(self, response):
            assert response is retrieval_response
            return gate_decision

    class FailingAnswerGenerationService:
        def __init__(self, retriever, provider, **kwargs):
            self.retriever = retriever

        def answer(self, request):
            self.retriever.retrieve(request)
            raise RuntimeError("generation failed after retrieval")

    monkeypatch.setattr(
        evaluation,
        "AnswerGenerationService",
        FailingAnswerGenerationService,
    )
    answer_provider = evaluation.TimedProvider(SimpleNamespace())
    verifier = evaluation.TimedClaimVerifier(
        SimpleNamespace(provider=SimpleNamespace(events=[]))
    )
    rows = evaluation.run_test_queries(
        [make_query("Q1", True)],
        retriever=StubRetriever(),
        gate=StubGate(),
        answer_provider=answer_provider,
        verifier=verifier,
        evidence_by_query={"Q1": []},
    )

    assert rows[0]["outcome"] == "error"
    assert rows[0]["gate_status"] == "insufficient"
    assert rows[0]["gate_reason"] == "no_candidates"
    assert rows[0]["retrieval_succeeded"] is True
    assert rows[0]["error_stage"] == "retrieval_or_orchestration"


def test_context_metrics_export_uses_retrieved_passages_even_when_answer_abstains(
    monkeypatch,
):
    hit = SimpleNamespace(
        chunk_id="chunk-1",
        rank=1,
        filename="manual.md",
        page_number=4,
        score=0.92,
        score_type="rrf",
        text="The exact retrieved passage.",
        metadata={"source_path": "docs/manual.md"},
    )
    retrieval_response = SimpleNamespace(
        query="Question Q1?",
        results=[hit],
    )

    class StubRetriever:
        def retrieve(self, request):
            return retrieval_response

    class StubAnswerGenerationService:
        def __init__(self, retriever, provider, **kwargs):
            self.retriever = retriever

        def answer(self, request):
            return SimpleNamespace(
                retrieval=self.retriever.retrieve(request),
                evidence_decision=SimpleNamespace(
                    status="insufficient", reason="below_threshold", top_score=0.1
                ),
                answer=SimpleNamespace(
                    status="abstained", claims=[], abstention_reason="Not enough evidence"
                ),
                citation_validation=None,
                semantic_verification=None,
            )

    monkeypatch.setattr(
        evaluation, "AnswerGenerationService", StubAnswerGenerationService
    )
    exported = []
    answer_provider = evaluation.TimedProvider(SimpleNamespace())
    verifier = evaluation.TimedClaimVerifier(
        SimpleNamespace(provider=SimpleNamespace(events=[]))
    )
    answer_metric_callbacks = []

    rows = evaluation.run_test_queries(
        [make_query("Q1", True)],
        retriever=StubRetriever(),
        gate=object(),
        answer_provider=answer_provider,
        verifier=verifier,
        evidence_by_query={"Q1": []},
        on_context_metrics_input=lambda query_id, retrieval: exported.append(
            (query_id, retrieval)
        ),
        on_answer_metrics_input=lambda query_id, response: answer_metric_callbacks.append(
            (query_id, response)
        ),
    )

    assert rows[0]["outcome"] == "abstained"
    assert rows[0]["retrieval_succeeded"] is True
    assert len(exported) == 1
    assert exported[0][0] == "Q1"
    assert exported[0][1] is retrieval_response
    assert answer_metric_callbacks[0][0] == "Q1"
    assert answer_metric_callbacks[0][1].answer.status == "abstained"
