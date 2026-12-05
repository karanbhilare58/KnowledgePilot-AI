"""Low-overhead, explicitly calibrated evidence sufficiency decisions.

The gate deliberately does not interpret retrieval scores as probabilities.
Scores have different scales for cosine, BM25, RRF, and cross-encoder results,
so each score type needs its own threshold measured on a held-out evaluation
set. With no calibrated threshold configured, the safe result is abstention.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.retrieval.schema import RetrievalResponse

ScoreType = Literal["cosine", "bm25", "rrf", "reranker"]
_SUPPORTED_SCORE_TYPES = {"cosine", "bm25", "rrf", "reranker"}


class EvidenceGateDecision(BaseModel):
    """Outcome of checking whether retrieved evidence meets a score policy."""

    model_config = ConfigDict(frozen=True)

    status: Literal["sufficient", "insufficient", "uncalibrated"]
    can_generate_answer: bool
    reason: Literal[
        "no_candidates",
        "score_type_not_calibrated",
        "below_minimum_score",
        "meets_minimum_score",
    ]
    score_type: ScoreType | None = None
    top_score: float | None = None
    minimum_score: float | None = None


class EvidenceSufficiencyGate:
    """Apply a per-score-type minimum to the highest-ranked retrieval hit.

    Thresholds must be calibrated on representative, held-out answerable and
    unanswerable queries. An empty mapping is intentionally the default: the
    gate abstains rather than treating uncalibrated scores as confidence.

    This is a cheap first-stage filter, not proof that evidence entails an
    answer. A production answer pipeline should verify generated claims against
    cited passages and abstain when support is incomplete.
    """

    def __init__(
        self,
        minimum_score_by_type: Mapping[ScoreType, float] | None = None,
    ) -> None:
        thresholds = dict(minimum_score_by_type or {})
        unsupported = set(thresholds) - _SUPPORTED_SCORE_TYPES
        if unsupported:
            raise ValueError(
                "Unsupported retrieval score type(s): "
                + ", ".join(sorted(unsupported))
            )
        for score_type, threshold in thresholds.items():
            if not math.isfinite(threshold):
                raise ValueError(
                    f"Threshold for {score_type} must be a finite number"
                )
        self.minimum_score_by_type = thresholds

    def evaluate(self, response: RetrievalResponse) -> EvidenceGateDecision:
        """Return a fail-closed decision for one retrieval response."""

        if not response.results:
            return EvidenceGateDecision(
                status="insufficient",
                can_generate_answer=False,
                reason="no_candidates",
            )

        score_types = {hit.score_type for hit in response.results}
        if len(score_types) != 1:
            raise ValueError(
                "A retrieval response must contain one score type; score scales "
                "cannot be compared within a mixed result set"
            )

        score_type = next(iter(score_types))
        top_score = response.results[0].score
        if not math.isfinite(top_score):
            raise ValueError("Top retrieval score must be a finite number")

        minimum_score = self.minimum_score_by_type.get(score_type)
        if minimum_score is None:
            return EvidenceGateDecision(
                status="uncalibrated",
                can_generate_answer=False,
                reason="score_type_not_calibrated",
                score_type=score_type,
                top_score=top_score,
            )

        sufficient = top_score >= minimum_score
        return EvidenceGateDecision(
            status="sufficient" if sufficient else "insufficient",
            can_generate_answer=sufficient,
            reason="meets_minimum_score" if sufficient else "below_minimum_score",
            score_type=score_type,
            top_score=top_score,
            minimum_score=minimum_score,
        )