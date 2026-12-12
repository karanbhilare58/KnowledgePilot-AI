import pytest
from pydantic import ValidationError

from backend.generation import (
    AnswerClaim,
    GeneratedAnswer,
    build_evidence_context,
    validate_answer_citations,
)
from backend.retrieval.schema import RetrievalHit, RetrievalResponse


def make_hit(
    chunk_id: str,
    rank: int,
    text: str,
    *,
    filename: str = "manual.pdf",
    page_number: int = 1,
) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        chunk_id=chunk_id,
        document_id="document-1",
        filename=filename,
        file_type="pdf",
        text=text,
        page_number=page_number,
        chunk_index=rank - 1,
        score=0.9 - (rank * 0.01),
        score_type="cosine",
        citation=f"{filename}, p. {page_number}",
        start_char=0,
        end_char=len(text),
    )


def make_response(*hits: RetrievalHit) -> RetrievalResponse:
    return RetrievalResponse(
        query="How does the service refresh a token?",
        result_count=len(hits),
        results=list(hits),
    )


def test_context_builder_orders_by_rank_and_preserves_source_text():
    response = make_response(
        make_hit("chunk-2", 2, "  Second passage.\n"),
        make_hit("chunk-1", 1, "First passage."),
    )

    context = build_evidence_context(response)

    assert [item.evidence_id for item in context.passages] == [
        "chunk-1",
        "chunk-2",
    ]
    assert [item.text for item in context.passages] == [
        "First passage.",
        "  Second passage.\n",
    ]
    assert context.included_characters == len("First passage.") + len(
        "  Second passage.\n"
    )
    assert context.excluded_passages == 0


def test_context_builder_skips_whole_passages_that_exceed_character_budget():
    response = make_response(
        make_hit("large", 1, "x" * 12),
        make_hit("small", 2, "valid"),
    )

    context = build_evidence_context(response, max_characters=5)

    assert [item.evidence_id for item in context.passages] == ["small"]
    assert context.passages[0].text == "valid"
    assert context.included_characters == 5
    assert context.excluded_passages == 1


def test_context_builder_enforces_passage_limit():
    response = make_response(
        make_hit("one", 1, "one"),
        make_hit("two", 2, "two"),
        make_hit("three", 3, "three"),
    )

    context = build_evidence_context(response, max_passages=1)

    assert [item.evidence_id for item in context.passages] == ["one"]
    assert context.excluded_passages == 2


def test_context_builder_handles_empty_retrieval():
    context = build_evidence_context(make_response())

    assert context.passages == []
    assert context.included_characters == 0
    assert context.excluded_passages == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_passages": 0}, "max_passages"),
        ({"max_characters": 0}, "max_characters"),
    ],
)
def test_context_builder_rejects_non_positive_limits(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_evidence_context(make_response(), **kwargs)


def test_context_builder_rejects_duplicate_chunk_ids():
    response = make_response(
        make_hit("duplicate", 1, "first"),
        make_hit("duplicate", 2, "second"),
    )

    with pytest.raises(ValueError, match="duplicate chunk IDs"):
        build_evidence_context(response)


def test_context_builder_does_not_mutate_retrieval_response():
    response = make_response(
        make_hit("second", 2, "Second"),
        make_hit("first", 1, "First"),
    )
    original_ids = [hit.chunk_id for hit in response.results]

    build_evidence_context(response)

    assert [hit.chunk_id for hit in response.results] == original_ids


def test_answered_response_requires_claims_with_evidence_ids():
    with pytest.raises(ValidationError, match="at least one claim"):
        GeneratedAnswer(status="answered")

    with pytest.raises(ValidationError):
        AnswerClaim(text="A factual statement.", evidence_ids=[])


def test_abstained_response_requires_reason_and_cannot_have_claims():
    with pytest.raises(ValidationError, match="requires an abstention reason"):
        GeneratedAnswer(status="abstained")

    with pytest.raises(ValidationError, match="cannot contain answer claims"):
        GeneratedAnswer(
            status="abstained",
            claims=[
                AnswerClaim(text="A factual statement.", evidence_ids=["chunk-1"])
            ],
            abstention_reason="Insufficient evidence.",
        )


def test_valid_citations_must_reference_evidence_in_the_context():
    context = build_evidence_context(
        make_response(make_hit("chunk-1", 1, "The token expires after 60 minutes."))
    )
    answer = GeneratedAnswer(
        status="answered",
        claims=[
            AnswerClaim(
                text="The token expires after 60 minutes.",
                evidence_ids=["chunk-1"],
            )
        ],
    )

    report = validate_answer_citations(answer, context)

    assert report.valid is True
    assert report.errors == []
    assert report.cited_evidence_ids == ["chunk-1"]


def test_unknown_citation_ids_are_rejected():
    context = build_evidence_context(
        make_response(make_hit("chunk-1", 1, "The token expires after 60 minutes."))
    )
    answer = GeneratedAnswer(
        status="answered",
        claims=[
            AnswerClaim(
                text="The token expires after 30 minutes.",
                evidence_ids=["invented-chunk"],
            )
        ],
    )

    report = validate_answer_citations(answer, context)

    assert report.valid is False
    assert report.errors == [
        "Claim 1 cites unknown evidence ID: invented-chunk"
    ]


def test_repeated_evidence_ids_are_deduplicated_within_a_claim():
    claim = AnswerClaim(
        text="A statement.",
        evidence_ids=["chunk-1", "chunk-1"],
    )

    assert claim.evidence_ids == ["chunk-1"]


def test_abstention_passes_citation_integrity_without_claims():
    context = build_evidence_context(make_response())
    answer = GeneratedAnswer(
        status="abstained",
        abstention_reason="No supporting passages were retrieved.",
    )

    report = validate_answer_citations(answer, context)

    assert report.valid is True
    assert report.cited_evidence_ids == []
