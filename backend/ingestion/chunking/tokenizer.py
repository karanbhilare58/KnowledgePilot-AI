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