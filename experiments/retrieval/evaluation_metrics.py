"""Evidence-span retrieval metrics shared by offline evaluation runs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from backend.retrieval.schema import RetrievalHit


@dataclass(frozen=True, slots=True)
class GoldEvidenceSpan:
    """A manually labeled source span with an integer relevance grade."""

    source: str
    start_char: int
    end_char: int
    grade: int


def evaluate_ranked_hits(
    hits: Sequence[RetrievalHit],
    gold_evidence: Sequence[GoldEvidenceSpan],
    *,
    cutoffs: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Compute Hit/Precision/Recall/nDCG at K and MRR over evidence spans.

    A retrieved chunk covers a gold item only when it comes from the same
    source and fully contains that item's manually labeled character span.
    Each gold span counts once, even if overlapping chunks repeat it.
    """

    if not cutoffs or any(cutoff <= 0 for cutoff in cutoffs):
        raise ValueError("cutoffs must contain positive integers")
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("cutoffs must be unique")
    if any(item.grade < 1 or item.grade > 3 for item in gold_evidence):
        raise ValueError("gold relevance grades must be between 1 and 3")
    if any(item.start_char < 0 or item.end_char <= item.start_char for item in gold_evidence):
        raise ValueError("gold evidence spans must have valid half-open offsets")

    ordered_hits = list(hits)
    max_cutoff = max(cutoffs)
    ranked = ordered_hits[:max_cutoff]
    covered: set[int] = set()
    gains_by_rank: list[float] = []
    relevant_by_rank: list[bool] = []
    first_relevant_rank: int | None = None

    for rank, hit in enumerate(ranked, start=1):
        source = str(hit.metadata.get("source_path", ""))
        newly_covered = [
            index
            for index, evidence in enumerate(gold_evidence)
            if index not in covered
            and source == evidence.source
            and hit.start_char <= evidence.start_char
            and hit.end_char >= evidence.end_char
        ]
        covered.update(newly_covered)
        best_grade = max(
            (gold_evidence[index].grade for index in newly_covered),
            default=0,
        )
        gains_by_rank.append(float(2**best_grade - 1) if best_grade else 0.0)
        relevant = bool(newly_covered)
        relevant_by_rank.append(relevant)
        if relevant and first_relevant_rank is None:
            first_relevant_rank = rank

    result: dict[str, Any] = {
        "gold_evidence_count": len(gold_evidence),
        "retrieved_count": len(ranked),
        "mrr": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
    }

    for cutoff in cutoffs:
        relevant_count = sum(relevant_by_rank[:cutoff])
        covered_count = len(
            {
                index
                for index, evidence in enumerate(gold_evidence)
                if any(
                    str(hit.metadata.get("source_path", "")) == evidence.source
                    and hit.start_char <= evidence.start_char
                    and hit.end_char >= evidence.end_char
                    for hit in ranked[:cutoff]
                )
            }
        )
        dcg = sum(
            gain / math.log2(rank + 1)
            for rank, gain in enumerate(gains_by_rank[:cutoff], start=1)
        )
        ideal_gains = sorted(
            (float(2**item.grade - 1) for item in gold_evidence),
            reverse=True,
        )[:cutoff]
        ideal_dcg = sum(
            gain / math.log2(rank + 1)
            for rank, gain in enumerate(ideal_gains, start=1)
        )

        result[f"hit_at_{cutoff}"] = int(relevant_count > 0)
        result[f"precision_at_{cutoff}"] = relevant_count / cutoff
        result[f"recall_at_{cutoff}"] = (
            covered_count / len(gold_evidence) if gold_evidence else 0.0
        )
        result[f"ndcg_at_{cutoff}"] = dcg / ideal_dcg if ideal_dcg else 0.0

    return result