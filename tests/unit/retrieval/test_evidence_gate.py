import pytest

from backend.retrieval import (
    EvidenceSufficiencyGate,
    RetrievalHit,
    RetrievalResponse,
)


def make_hit(score: float, *, score_type: str = "cosine", rank: int = 1) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        chunk_id=f"chunk-{rank}",
        document_id="document-1",
        filename="manual.pdf",
        file_type="pdf",
        text="A retrieved evidence passage.",
        chunk_index=rank - 1,
        score=score,
        score_type=score_type,
        citation="manual.pdf, p. 1",
        start_char=0,
        end_char=30,
    )


def make_response(*hits: RetrievalHit) -> RetrievalResponse:
    return RetrievalResponse(
        query="question",
        result_count=len(hits),
        results=list(hits),
    )


def test_default_gate_abstains_until_score_type_is_calibrated():
    decision = EvidenceSufficiencyGate().evaluate(make_response(make_hit(0.91)))

    assert decision.status == "uncalibrated"
    assert decision.can_generate_answer is False
    assert decision.reason == "score_type_not_calibrated"
    assert decision.score_type == "cosine"
    assert decision.top_score == 0.91
    assert decision.minimum_score is None


def test_configured_threshold_allows_a_score_that_meets_the_cutoff():
    gate = EvidenceSufficiencyGate(minimum_score_by_type={"cosine": 0.8})

    decision = gate.evaluate(make_response(make_hit(0.8)))

    assert decision.status == "sufficient"
    assert decision.can_generate_answer is True
    assert decision.reason == "meets_minimum_score"
    assert decision.minimum_score == 0.8


def test_configured_threshold_rejects_a_score_below_the_cutoff():
    gate = EvidenceSufficiencyGate(minimum_score_by_type={"bm25": 5.0})

    decision = gate.evaluate(make_response(make_hit(4.99, score_type="bm25")))

    assert decision.status == "insufficient"
    assert decision.can_generate_answer is False
    assert decision.reason == "below_minimum_score"


def test_empty_retrieval_response_is_insufficient_without_calibration():
    decision = EvidenceSufficiencyGate().evaluate(make_response())

    assert decision.status == "insufficient"
    assert decision.reason == "no_candidates"
    assert decision.can_generate_answer is False


def test_gate_rejects_mixed_score_types_in_one_response():
    response = make_response(
        make_hit(0.8, score_type="cosine"),
        make_hit(0.04, score_type="rrf", rank=2),
    )

    with pytest.raises(ValueError, match="one score type"):
        EvidenceSufficiencyGate().evaluate(response)


def test_gate_rejects_non_finite_thresholds_and_scores():
    with pytest.raises(ValueError, match="finite"):
        EvidenceSufficiencyGate(minimum_score_by_type={"cosine": float("nan")})

    response = make_response(make_hit(float("inf")))
    with pytest.raises(ValueError, match="finite"):
        EvidenceSufficiencyGate().evaluate(response)


def test_gate_rejects_unknown_score_type_configuration():
    with pytest.raises(ValueError, match="Unsupported retrieval score type"):
        EvidenceSufficiencyGate(minimum_score_by_type={"unknown": 0.5})  # type: ignore[dict-item]