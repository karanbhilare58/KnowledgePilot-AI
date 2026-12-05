"""Evidence-span retrieval metrics shared by offline evaluation runs."""

from __future__ import annotations

import itertools
import math
import statistics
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


def summarize_score_thresholds(query_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Describe how well a top-result score separates answerable queries.

    The best threshold is selected and measured on the same sample, so it is
    an optimistic diagnostic only. It must not be promoted to a runtime policy
    without calibration and a separate held-out test set.
    """

    answerable_scores: list[float] = []
    unanswerable_scores: list[float] = []
    score_types: set[str] = set()
    answerable_without_candidates = 0
    unanswerable_without_candidates = 0

    for item in query_results:
        top_results = item.get("top_results", [])
        score: float | None = None
        if top_results:
            score = float(top_results[0]["score"])
            if not math.isfinite(score):
                raise ValueError("Top retrieval scores must be finite numbers")
            score_types.update(str(hit["score_type"]) for hit in top_results)
        if item["answerable"]:
            if score is None:
                answerable_without_candidates += 1
            else:
                answerable_scores.append(score)
        elif score is None:
            unanswerable_without_candidates += 1
        else:
            unanswerable_scores.append(score)

    def describe(values: list[float]) -> dict[str, float | int]:
        return {
            "count": len(values),
            "min": min(values) if values else 0.0,
            "median": statistics.median(values) if values else 0.0,
            "max": max(values) if values else 0.0,
        }

    answerable_summary = describe(answerable_scores)
    unanswerable_summary = describe(unanswerable_scores)
    ranges_overlap = bool(
        answerable_scores
        and unanswerable_scores
        and not (
            answerable_summary["max"] < unanswerable_summary["min"]
            or unanswerable_summary["max"] < answerable_summary["min"]
        )
    )
    correctly_separated = bool(
        answerable_scores
        and unanswerable_scores
        and unanswerable_summary["max"] < answerable_summary["min"]
    )

    # No result is treated as a rejection. Candidate thresholds cover every
    # possible split of the observed scores, including accept-all/reject-all.
    observed = sorted(set(answerable_scores + unanswerable_scores))
    candidates: list[float] = []
    if observed:
        candidates.append(math.nextafter(observed[0], -math.inf))
        candidates.extend(
            (left + right) / 2.0
            for left, right in itertools.pairwise(observed)
        )
        candidates.append(math.nextafter(observed[-1], math.inf))

    total_answerable = sum(bool(item["answerable"]) for item in query_results)
    total_unanswerable = len(query_results) - total_answerable
    best: tuple[float, float, float] | None = None
    best_threshold: float | None = None
    for threshold in candidates:
        accepted_answerable = sum(score >= threshold for score in answerable_scores)
        # No candidates is a fail-closed rejection, not a missing observation.
        rejected_unanswerable = unanswerable_without_candidates + sum(
            score < threshold for score in unanswerable_scores
        )
        answerable_acceptance = (
            accepted_answerable / total_answerable if total_answerable else 0.0
        )
        unanswerable_rejection = (
            rejected_unanswerable / total_unanswerable
            if total_unanswerable
            else 0.0
        )
        balanced_accuracy = (answerable_acceptance + unanswerable_rejection) / 2.0
        candidate = (
            balanced_accuracy,
            answerable_acceptance,
            unanswerable_rejection,
        )
        if best is None or candidate > best:
            best = candidate
            best_threshold = threshold

    if len(score_types) > 1:
        raise ValueError(
            "Score threshold diagnostics must evaluate one score type at a time"
        )

    score_type = next(iter(score_types)) if score_types else None
    return {
        "score_type": score_type,
        "mixed_score_types": False,
        "answerable_top_score": answerable_summary,
        "unanswerable_top_score": unanswerable_summary,
        "answerable_without_candidates": answerable_without_candidates,
        "unanswerable_without_candidates": unanswerable_without_candidates,
        "ranges_overlap": ranges_overlap,
        "separable_in_correct_direction": correctly_separated,
        "best_in_sample_threshold": best_threshold,
        "best_in_sample_balanced_accuracy": best[0] if best else 0.0,
        "best_in_sample_answerable_acceptance": best[1] if best else 0.0,
        "best_in_sample_unanswerable_rejection": best[2] if best else 0.0,
    }


def evaluate_threshold_policy(
    query_results: Sequence[dict[str, Any]],
    *,
    threshold: float,
    score_type: str,
) -> dict[str, Any]:
    """Evaluate a pre-selected score cutoff without re-tuning it on these rows.

    This function is intended for an untouched evaluation split. Empty result
    lists fail closed (the system abstains). All returned hits must use the
    same score type as the calibration policy; raw scores from different
    retrieval stages are not comparable.
    """

    if not math.isfinite(threshold):
        raise ValueError("Threshold must be a finite number")
    if score_type not in {"cosine", "bm25", "rrf", "reranker"}:
        raise ValueError(f"Unsupported score type: {score_type}")

    answerable_count = sum(bool(item["answerable"]) for item in query_results)
    unanswerable_count = len(query_results) - answerable_count
    answerable_accepted = 0
    unanswerable_rejected = 0
    no_candidate_count = 0

    for item in query_results:
        top_results = item.get("top_results", [])
        if not top_results:
            no_candidate_count += 1
            accepted = False
        else:
            result_score_types = {str(hit["score_type"]) for hit in top_results}
            if result_score_types != {score_type}:
                raise ValueError(
                    "Held-out results must contain only the calibrated score type"
                )
            top_score = float(top_results[0]["score"])
            if not math.isfinite(top_score):
                raise ValueError("Held-out top retrieval scores must be finite")
            accepted = top_score >= threshold

        if item["answerable"] and accepted:
            answerable_accepted += 1
        elif not item["answerable"] and not accepted:
            unanswerable_rejected += 1

    answerable_acceptance = (
        answerable_accepted / answerable_count if answerable_count else 0.0
    )
    unanswerable_rejection = (
        unanswerable_rejected / unanswerable_count if unanswerable_count else 0.0
    )

    return {
        "score_type": score_type,
        "threshold_from_calibration": threshold,
        "query_count": len(query_results),
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "no_candidate_count": no_candidate_count,
        "answerable_accepted": answerable_accepted,
        "unanswerable_rejected": unanswerable_rejected,
        "answerable_acceptance": answerable_acceptance,
        "unanswerable_rejection": unanswerable_rejection,
        "false_abstention_rate": 1.0 - answerable_acceptance,
        "false_acceptance_rate": 1.0 - unanswerable_rejection,
        "balanced_accuracy": (answerable_acceptance + unanswerable_rejection) / 2.0,
    }