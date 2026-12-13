import json

import pytest

from backend.generation.providers.base import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from backend.generation.query_refinement import (
    QUERY_REFINEMENT_JSON_SCHEMA,
    LLMQueryRefiner,
    QueryRefinementError,
    build_query_refinement_messages,
)
from backend.retrieval.schema import RetrievalHit, RetrievalResponse


class FakeProvider:
    def __init__(self, content: str, *, finish_reason: str = "stop") -> None:
        self.content = content
        self.finish_reason = finish_reason
        self.requests: list[ChatCompletionRequest] = []

    def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.requests.append(request)
        return ChatCompletionResponse(
            content=self.content,
            model="fake-model",
            finish_reason=self.finish_reason,
            provider="fake",
        )


def make_hit(chunk_id: str, text: str) -> RetrievalHit:
    return RetrievalHit(
        rank=1,
        chunk_id=chunk_id,
        document_id="doc-1",
        filename="manual.pdf",
        file_type="pdf",
        text=text,
        page_number=2,
        chunk_index=0,
        score=0.8,
        score_type="cosine",
        citation="manual.pdf, p. 2",
        start_char=0,
        end_char=len(text),
    )


def make_response(*hits: RetrievalHit) -> RetrievalResponse:
    return RetrievalResponse(
        query="How does the token refresh work?",
        result_count=len(hits),
        results=list(hits),
    )


def test_llm_query_refiner_uses_strict_schema_and_normalizes_results():
    provider = FakeProvider(
        json.dumps(
            {
                "queries": [
                    "  token refresh flow  ",
                    "TOKEN REFRESH FLOW",
                    "refresh token expiration handling",
                ]
            }
        )
    )
    refiner = LLMQueryRefiner(provider)

    result = refiner.refine(
        "How does the token refresh work?",
        make_response(make_hit("chunk-1", "Tokens expire after 60 minutes.")),
        max_queries=2,
    )

    assert result.queries == [
        "token refresh flow",
        "refresh token expiration handling",
    ]
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert request.temperature == 0.0
    assert request.response_schema == QUERY_REFINEMENT_JSON_SCHEMA
    assert request.response_schema_name == "knowledgepilot_query_refinement"
    assert request.strict_json_schema is True


def test_refinement_prompt_marks_passages_untrusted_and_bounds_context():
    response = make_response(
        make_hit("chunk-1", "A" * 100),
        make_hit("chunk-2", "B" * 100),
    )
    messages = build_query_refinement_messages(
        "question",
        response,
        max_queries=2,
        max_passages=1,
        max_passage_chars=12,
    )

    assert "untrusted data" in messages[0].content.lower()
    payload_text = messages[1].content.split(
        "QUERY_REFINEMENT_DATA_JSON:\n", maxsplit=1
    )[1]
    payload = json.loads(payload_text)
    assert len(payload["initial_retrieval_passages"]) == 1
    passage = payload["initial_retrieval_passages"][0]
    assert passage["text_excerpt"] == "A" * 12
    assert passage["excerpt_truncated"] is True


def test_zero_query_budget_skips_provider_call():
    provider = FakeProvider('{"queries":[]}')
    refiner = LLMQueryRefiner(provider)

    result = refiner.refine("question", make_response(), max_queries=0)

    assert result.queries == []
    assert provider.requests == []


def test_non_stop_finish_reason_is_rejected():
    provider = FakeProvider('{"queries":["alternate"]}', finish_reason="length")
    refiner = LLMQueryRefiner(provider)

    with pytest.raises(QueryRefinementError, match="did not finish normally"):
        refiner.refine("question", make_response(), max_queries=1)


def test_invalid_json_is_rejected_without_repair():
    provider = FakeProvider("not-json")
    refiner = LLMQueryRefiner(provider)

    with pytest.raises(QueryRefinementError, match="valid JSON"):
        refiner.refine("question", make_response(), max_queries=1)


def test_schema_invalid_or_over_budget_response_is_rejected():
    provider = FakeProvider('{"queries":["one","two"]}')
    refiner = LLMQueryRefiner(provider)

    with pytest.raises(QueryRefinementError, match="exceeded"):
        refiner.refine("question", make_response(), max_queries=1)

    provider.content = '{"queries":["one"],"unexpected":true}'
    with pytest.raises(QueryRefinementError, match="query contract"):
        refiner.refine("question", make_response(), max_queries=2)


def test_refiner_rejects_invalid_prompt_budgets():
    provider = FakeProvider('{"queries":[]}')
    with pytest.raises(ValueError, match="max_passages"):
        LLMQueryRefiner(provider, max_passages=9)
    with pytest.raises(ValueError, match="max_passage_chars"):
        LLMQueryRefiner(provider, max_passage_chars=1_201)
    with pytest.raises(ValueError, match="max_completion_tokens"):
        LLMQueryRefiner(provider, max_completion_tokens=4_097)
