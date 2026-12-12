"""Deterministic evidence selection for answer-generation requests."""

from backend.generation.schema import EvidenceContext, EvidencePassage
from backend.retrieval.schema import RetrievalResponse


def build_evidence_context(
    response: RetrievalResponse,
    *,
    max_passages: int = 8,
    max_characters: int = 12_000,
) -> EvidenceContext:
    """Build a bounded context without truncating or rewriting source passages.

    Passages are considered in retrieval-rank order. A passage that does not fit
    is skipped as a whole, so its text and source offsets are never silently
    altered. The character limit is a provider-neutral safety bound, not a
    substitute for counting tokens in the eventual model prompt.
    """

    if max_passages < 1:
        raise ValueError("max_passages must be at least 1")
    if max_characters < 1:
        raise ValueError("max_characters must be at least 1")

    ordered_hits = sorted(response.results, key=lambda hit: hit.rank)
    evidence_ids = [hit.chunk_id for hit in ordered_hits]
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("Retrieval response contains duplicate chunk IDs")

    passages: list[EvidencePassage] = []
    included_characters = 0
    excluded_passages = 0

    for hit in ordered_hits:
        if len(passages) >= max_passages:
            excluded_passages += 1
            continue

        text_length = len(hit.text)
        if not hit.text.strip() or included_characters + text_length > max_characters:
            excluded_passages += 1
            continue

        passages.append(
            EvidencePassage(
                evidence_id=hit.chunk_id,
                rank=hit.rank,
                filename=hit.filename,
                citation=hit.citation,
                page_number=hit.page_number,
                text=hit.text,
            )
        )
        included_characters += text_length

    return EvidenceContext(
        question=response.query,
        passages=passages,
        included_characters=included_characters,
        excluded_passages=excluded_passages,
    )
