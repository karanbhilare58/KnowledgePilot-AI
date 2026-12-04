"""A deterministic lexical tokenizer used as a replaceable baseline.

This tokenizer identifies word-like and punctuation spans. Its units are useful
for deterministic chunking, but they are NOT equivalent to Qwen, BGE, or other
model-specific subword tokens. Replace it with the selected model tokenizer when
model-specific token budgets are required.
"""

import re
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """A token-like unit and its half-open character offsets in the source text."""

    text: str
    start: int
    end: int


class Tokenizer(Protocol):
    """Interface required by the document chunker."""

    name: str

    def tokenize(self, text: str) -> list[TokenSpan]:
        """Return token spans in source-text order."""


class RegexTokenizer:
    """Split text into Unicode word-like runs and individual punctuation marks."""

    name = "regex_word_punctuation_v1"
    _pattern = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

    def tokenize(self, text: str) -> list[TokenSpan]:
        return [
            TokenSpan(
                text=match.group(0),
                start=match.start(),
                end=match.end(),
            )
            for match in self._pattern.finditer(text)
        ]


class HuggingFaceTokenizer:
    """Adapter for a Hugging Face fast tokenizer with character offsets.

    Special tokens are excluded from the returned spans. The embedding model
    adds its own special tokens at encode time; callers must leave enough room
    for them inside the model's maximum sequence length.
    """

    def __init__(self, tokenizer: object, model_name: str | None = None) -> None:
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "A Hugging Face fast tokenizer is required for character offsets"
            )
        self._tokenizer = tokenizer
        resolved_name = model_name or getattr(tokenizer, "name_or_path", "unknown")
        self.name = f"huggingface:{resolved_name}"

    def tokenize(self, text: str) -> list[TokenSpan]:
        encoded = self._tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            # The tokenizer sees whole source documents before chunking. Those
            # inputs may exceed the model limit by design; they are never sent
            # to the model. The encoder validates each final chunk separately.
            verbose=False,
        )
        offsets = encoded["offset_mapping"]

        # A fast tokenizer called with one string returns a flat offset list.
        # Fail clearly rather than silently accepting an unexpected batch shape.
        if offsets and isinstance(offsets[0][0], (list, tuple)):
            raise ValueError("Expected a single text input, not a tokenizer batch")

        spans: list[TokenSpan] = []
        for start, end in offsets:
            if start == end:
                continue
            spans.append(
                TokenSpan(
                    text=text[start:end],
                    start=start,
                    end=end,
                )
            )
        return spans