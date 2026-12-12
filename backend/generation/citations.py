"""Structural validation of answer citations against supplied evidence."""

from backend.generation.schema import (
    CitationValidationReport,
    EvidenceContext,
    GeneratedAnswer,
)


def validate_answer_citations(
    answer: GeneratedAnswer,
    context: EvidenceContext,
) -> CitationValidationReport:
    """Reject citations that do not refer to passages in this generation context.

    A passing report confirms reference integrity only. It does not establish
    that a cited passage logically entails the associated claim; semantic
    support requires a separate verifier and evaluation.
    """

    available_ids = {passage.evidence_id for passage in context.passages}
    cited_ids: list[str] = []
    errors: list[str] = []

    for claim_index, claim in enumerate(answer.claims, start=1):
        for evidence_id in claim.evidence_ids:
            if evidence_id not in available_ids:
                errors.append(
                    f"Claim {claim_index} cites unknown evidence ID: {evidence_id}"
                )
            if evidence_id not in cited_ids:
                cited_ids.append(evidence_id)

    return CitationValidationReport(
        valid=not errors,
        errors=errors,
        cited_evidence_ids=cited_ids,
    )
