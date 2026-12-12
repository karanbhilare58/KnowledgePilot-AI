import pytest

from backend.generation.parsing import (
    StructuredOutputError,
    parse_generated_answer,
)
from backend.generation.providers.base import ChatCompletionResponse


def make_completion(
    content: str,
    *,
    finish_reason: str = "stop",
) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        content=content,
        model="test-model",
        finish_reason=finish_reason,
        provider="fake",
    )


def test_parser_accepts_a_well_formed_answer():
    result = parse_generated_answer(
        make_completion(
            '{"status":"answered","claims":[{"text":"TTL is 60 seconds.",'
            '"evidence_ids":["chunk-17"]}],"abstention_reason":null}'
        )
    )

    assert result.status == "answered"
    assert result.claims[0].text == "TTL is 60 seconds."
    assert result.claims[0].evidence_ids == ["chunk-17"]


def test_parser_accepts_a_well_formed_abstention():
    result = parse_generated_answer(
        make_completion(
            '{"status":"abstained","claims":[],"abstention_reason":'
            '"The supplied passages do not state a TTL."}'
        )
    )

    assert result.status == "abstained"
    assert result.claims == []
    assert result.abstention_reason == "The supplied passages do not state a TTL."


def test_parser_rejects_malformed_json_without_repair():
    with pytest.raises(StructuredOutputError, match="not valid JSON"):
        parse_generated_answer(make_completion('{"status": "answered"'))


def test_parser_rejects_non_object_json():
    with pytest.raises(StructuredOutputError, match="must be a JSON object"):
        parse_generated_answer(make_completion('["answered"]'))


def test_parser_rejects_schema_invalid_json():
    with pytest.raises(StructuredOutputError, match="does not match GeneratedAnswer"):
        parse_generated_answer(
            make_completion(
                '{"status":"answered","claims":[],"abstention_reason":null}'
            )
        )


def test_parser_rejects_unknown_top_level_fields():
    with pytest.raises(StructuredOutputError, match="Extra inputs are not permitted"):
        parse_generated_answer(
            make_completion(
                '{"status":"abstained","claims":[],"abstention_reason":"No support.",'
                '"unexpected":"extra"}'
            )
        )


def test_parser_rejects_unknown_claim_fields():
    with pytest.raises(StructuredOutputError, match="Extra inputs are not permitted"):
        parse_generated_answer(
            make_completion(
                '{"status":"answered","claims":[{"text":"A claim.",'
                '"evidence_ids":["chunk-1"],"confidence":0.99}],'
                '"abstention_reason":null}'
            )
        )


def test_parser_rejects_non_stop_finish_reasons():
    with pytest.raises(StructuredOutputError, match="truncated"):
        parse_generated_answer(
            make_completion(
                '{"status":"answered","claims":[],"abstention_reason":null}',
                finish_reason="length",
            )
        )

    with pytest.raises(StructuredOutputError, match="normal response"):
        parse_generated_answer(
            make_completion('{"status":"abstained"}', finish_reason="tool_calls")
        )
