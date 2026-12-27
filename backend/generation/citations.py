"""Citation integrity validation and Markdown rendering."""

import html
import re

from backend.generation.schema import (
    CitationValidationReport,
    EvidenceContext,
    GeneratedAnswer,
)


class CitationRenderingError(ValueError):
    """Raised when an answer cannot be rendered with resolvable sources."""


_MARKDOWN_INLINE_SPECIAL = re.compile(r"([\\\x60*_{}\[\]()!#|~:])")


def _escape_untrusted_markdown_text(value: str) -> str:
    """Render model text as inert single-line Markdown text.

    The renderer owns the surrounding bullets and citation markers. Model
    content must not create raw HTML, Markdown links/images, emphasis, code
    spans, headings, or additional block structure in downstream renderers.
    """

    flattened = " ".join(value.split())
    escaped_markdown = _MARKDOWN_INLINE_SPECIAL.sub(
        lambda match: chr(92) + match.group(1),
        flattened,
    )
    return html.escape(escaped_markdown, quote=False)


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


def _inline_code(value: str) -> str:
    """Wrap source metadata in a Markdown code span without breaking backticks."""

    longest_run = 0
    current_run = 0
    for character in value:
        if character == "`":
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0
    delimiter = "`" * (longest_run + 1)
    padding = " " if value.startswith("`") or value.endswith("`") else ""
    return f"{delimiter}{padding}{value}{padding}{delimiter}"


def render_markdown_answer(
    answer: GeneratedAnswer,
    context: EvidenceContext | None = None,
) -> str:
    """Render a validated answer as Markdown with numbered source references.

    Citation numbers are assigned in first-use order and shared when multiple
    evidence chunks resolve to the same human-readable source citation. An
    answer containing an unknown evidence ID or blank source citation is
    rejected rather than rendered with a missing or misleading reference.

    Rendering is presentation only: a resolvable citation does not establish
    that its passage entails the associated claim. Model-generated claim and
    abstention text is escaped as inert single-line Markdown text. Callers should
    render the answer returned by ``AnswerGenerationService`` after semantic
    verification and use a renderer with raw HTML disabled.
    """

    if answer.status == "abstained":
        return (
            "**Unable to answer from the available evidence.**\n\n"
            f"{_escape_untrusted_markdown_text(answer.abstention_reason or '')}"
        )

    if context is None:
        raise CitationRenderingError(
            "Cannot render an answered response without its generation evidence context"
        )

    report = validate_answer_citations(answer, context)
    if not report.valid:
        details = "; ".join(report.errors)
        raise CitationRenderingError(
            f"Cannot render answer with unresolved citations: {details}"
        )

    passages_by_id = {
        passage.evidence_id: passage for passage in context.passages
    }
    citation_numbers: dict[str, int] = {}
    evidence_numbers: dict[str, int] = {}
    source_labels: list[str] = []
    rendered_claims: list[str] = []

    for claim in answer.claims:
        markers: list[str] = []
        for evidence_id in claim.evidence_ids:
            if evidence_id not in evidence_numbers:
                passage = passages_by_id[evidence_id]
                citation = " ".join(passage.citation.split())
                if not citation:
                    raise CitationRenderingError(
                        "Cannot render evidence with a blank source citation: "
                        f"{evidence_id}"
                    )

                if citation not in citation_numbers:
                    citation_numbers[citation] = len(source_labels) + 1
                    source_labels.append(citation)
                evidence_numbers[evidence_id] = citation_numbers[citation]

            number = evidence_numbers[evidence_id]
            marker = f"[{number}]"
            if marker not in markers:
                markers.append(marker)

        safe_claim = _escape_untrusted_markdown_text(claim.text)
        rendered_claims.append(f"- {safe_claim} {' '.join(markers)}")

    rendered = "\n".join(rendered_claims)
    if source_labels:
        rendered += "\n\n### Sources\n\n"
        rendered += "\n".join(
            f"{number}. {_inline_code(label)}"
            for number, label in enumerate(source_labels, start=1)
        )

    return rendered
