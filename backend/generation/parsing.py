"""Strict parsing of model output into the grounded answer contract."""

import json
from typing import Any

from pydantic import ValidationError

from backend.generation.providers.base import ChatCompletionResponse
from backend.generation.schema import GeneratedAnswer


class StructuredOutputError(ValueError):
    """The model response is incomplete, invalid JSON, or schema-invalid."""


def parse_generated_answer(
    completion: ChatCompletionResponse,
) -> GeneratedAnswer:
    """Validate a complete model response without repairing or guessing.

    Non-stop finish reasons are rejected. In particular, a length-limited
    response may contain a syntactically valid but incomplete JSON prefix.
    """

    if completion.finish_reason != "stop":
        if completion.finish_reason == "length":
            raise StructuredOutputError(
                "The model response was truncated by the completion-token limit"
            )
        raise StructuredOutputError(
            f"The model did not finish a normal response: {completion.finish_reason}"
        )

    try:
        payload: Any = json.loads(completion.content)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(
            f"The model response is not valid JSON (line {exc.lineno}, column {exc.colno})"
        ) from exc

    if not isinstance(payload, dict):
        raise StructuredOutputError("The model response must be a JSON object")

    try:
        return GeneratedAnswer.model_validate(payload, strict=True)
    except ValidationError as exc:
        issues = [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_url=False)
        ]
        detail = "; ".join(issues[:5])
        raise StructuredOutputError(
            f"The model response does not match GeneratedAnswer: {detail}"
        ) from exc
