import pytest

from backend.generation import (
    AnswerClaim,
    CitationRenderingError,
    EvidenceContext,
    EvidencePassage,
    GeneratedAnswer,
    render_markdown_answer,
)


def make_passage(
    evidence_id: str,
    *,
    filename: str = "manual.pdf",
    citation: str = "manual.pdf, p. 3",
    page_number: int | None = 3,
) -> EvidencePassage:
    return EvidencePassage(
        evidence_id=evidence_id,
        rank=1,
        filename=filename,
        citation=citation,
        page_number=page_number,
        text=f"Source text for {evidence_id}.",
    )


def make_context(*passages: EvidencePassage) -> EvidenceContext:
    return EvidenceContext(
        question="What does the manual say?",
        passages=list(passages),
        included_characters=sum(len(passage.text) for passage in passages),
        excluded_passages=0,
    )


def make_answer(*claims: AnswerClaim) -> GeneratedAnswer:
    return GeneratedAnswer(status="answered", claims=list(claims))


def test_renders_claim_with_one_source_reference():
    context = make_context(make_passage("chunk-1"))
    answer = make_answer(
        AnswerClaim(text="The timeout is 30 seconds.", evidence_ids=["chunk-1"])
    )

    rendered = render_markdown_answer(answer, context)

    assert rendered == (
        "- The timeout is 30 seconds. [1]\n\n"
        "### Sources\n\n"
        "1. `manual.pdf, p. 3`"
    )


def test_renders_multiple_sources_in_claim_citation_order():
    context = make_context(
        make_passage("chunk-a", filename="manual.pdf", citation="manual.pdf, p. 3"),
        make_passage(
            "chunk-b",
            filename="settings.md",
            citation="settings.md",
            page_number=None,
        ),
    )
    answer = make_answer(
        AnswerClaim(
            text="The timeout is configurable.",
            evidence_ids=["chunk-b", "chunk-a"],
        )
    )

    rendered = render_markdown_answer(answer, context)

    assert rendered == (
        "- The timeout is configurable. [1] [2]\n\n"
        "### Sources\n\n"
        "1. `settings.md`\n"
        "2. `manual.pdf, p. 3`"
    )


def test_reuses_source_number_for_same_citation_across_chunks_and_claims():
    context = make_context(
        make_passage("chunk-1"),
        make_passage("chunk-2", citation="manual.pdf, p. 3"),
        make_passage("chunk-3", citation="settings.md", page_number=None),
    )
    answer = make_answer(
        AnswerClaim(text="First statement.", evidence_ids=["chunk-1", "chunk-3"]),
        AnswerClaim(text="Second statement.", evidence_ids=["chunk-2"]),
    )

    rendered = render_markdown_answer(answer, context)

    assert "- First statement. [1] [2]" in rendered
    assert "- Second statement. [1]" in rendered
    assert rendered.count("1. `manual.pdf, p. 3`") == 1
    assert rendered.count("2. `settings.md`") == 1


def test_duplicate_evidence_id_across_claims_reuses_reference():
    context = make_context(make_passage("chunk-1"))
    answer = make_answer(
        AnswerClaim(text="First statement.", evidence_ids=["chunk-1"]),
        AnswerClaim(text="Second statement.", evidence_ids=["chunk-1"]),
    )

    rendered = render_markdown_answer(answer, context)

    assert rendered.count("[1]") == 2
    assert rendered.count("1. `manual.pdf, p. 3`") == 1


def test_unknown_evidence_id_fails_closed_instead_of_dropping_citation():
    context = make_context(make_passage("chunk-1"))
    answer = make_answer(
        AnswerClaim(text="Unsupported statement.", evidence_ids=["missing"])
    )

    with pytest.raises(CitationRenderingError, match="unknown evidence ID"):
        render_markdown_answer(answer, context)


def test_answered_response_requires_the_original_generation_context():
    answer = make_answer(
        AnswerClaim(text="A statement.", evidence_ids=["chunk-1"])
    )

    with pytest.raises(
        CitationRenderingError,
        match="without its generation evidence context",
    ):
        render_markdown_answer(answer)


def test_abstention_renders_reason_without_a_sources_section():
    answer = GeneratedAnswer(
        status="abstained",
        abstention_reason="The indexed documents do not contain this information.",
    )

    rendered = render_markdown_answer(answer)

    assert rendered == (
        "**Unable to answer from the available evidence.**\n\n"
        "The indexed documents do not contain this information."
    )
    assert "Sources" not in rendered


def test_blank_source_citation_is_rejected():
    context = make_context(
        make_passage("chunk-1", citation="   ")
    )
    answer = make_answer(
        AnswerClaim(text="A statement.", evidence_ids=["chunk-1"])
    )

    with pytest.raises(CitationRenderingError, match="blank source citation"):
        render_markdown_answer(answer, context)


def test_source_with_backticks_uses_a_safe_longer_code_span_delimiter():
    context = make_context(
        make_passage(
            "chunk-1",
            citation="`special` source.pdf",
        )
    )
    answer = make_answer(
        AnswerClaim(text="A statement.", evidence_ids=["chunk-1"])
    )

    rendered = render_markdown_answer(answer, context)

    assert "1. `` `special` source.pdf ``" in rendered


def test_model_claim_cannot_inject_html_or_active_markdown_links():
    context = make_context(make_passage("chunk-1"))
    answer = make_answer(
        AnswerClaim(
            text=(
                "Click [here](javascript:alert(1)) "
                "<img src=x onerror=alert(1)> **important** and `code`"
            ),
            evidence_ids=["chunk-1"],
        )
    )

    rendered = render_markdown_answer(answer, context)

    assert r"\[here\]\(javascript\:alert\(1\)\)" in rendered
    assert r"&lt;img src=x onerror=alert\(1\)&gt;" in rendered
    assert r"\*\*important\*\*" in rendered
    assert r"\`code\`" in rendered
    assert "<img" not in rendered


def test_model_claim_newlines_cannot_create_additional_markdown_blocks():
    context = make_context(make_passage("chunk-1"))
    answer = make_answer(
        AnswerClaim(
            text="Safe statement.\n\n# Injected heading",
            evidence_ids=["chunk-1"],
        )
    )

    rendered = render_markdown_answer(answer, context)

    assert r"- Safe statement. \# Injected heading [1]" in rendered
    assert "Injected heading\n" not in rendered


def test_abstention_reason_is_escaped_as_untrusted_text():
    answer = GeneratedAnswer(
        status="abstained",
        abstention_reason="<script>alert(1)</script> [open](javascript:alert(1))",
    )

    rendered = render_markdown_answer(answer)

    assert "&lt;script&gt;" in rendered
    assert "&lt;/script&gt;" in rendered
    assert r"\[open\]\(javascript\:alert\(1\)\)" in rendered
    assert "<script>" not in rendered
