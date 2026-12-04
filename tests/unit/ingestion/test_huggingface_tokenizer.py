import re

import pytest

from backend.ingestion.chunking import HuggingFaceTokenizer, chunk_document
from backend.ingestion.schema import Document


class FakeFastTokenizer:
    is_fast = True
    name_or_path = "fake-fast-tokenizer"

    def __call__(
        self,
        text,
        *,
        add_special_tokens,
        return_offsets_mapping,
        truncation,
        verbose,
    ):
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        assert truncation is False
        assert verbose is False
        offsets = [
            (match.start(), match.end())
            for match in re.finditer(r"\w+|[^\w\s]", text)
        ]
        return {"offset_mapping": offsets}


def test_huggingface_adapter_preserves_character_offsets():
    tokenizer = HuggingFaceTokenizer(FakeFastTokenizer(), model_name="test-model")

    spans = tokenizer.tokenize("RAG, retrieval!")

    assert [span.text for span in spans] == ["RAG", ",", "retrieval", "!"]
    assert "RAG, retrieval!"[spans[1].start:spans[2].end] == ", retrieval"
    assert tokenizer.name == "huggingface:test-model"


def test_huggingface_adapter_rejects_slow_tokenizers():
    class SlowTokenizer:
        is_fast = False

    with pytest.raises(ValueError, match="fast tokenizer"):
        HuggingFaceTokenizer(SlowTokenizer())


def test_model_tokenizer_controls_chunk_boundaries():
    tokenizer = HuggingFaceTokenizer(FakeFastTokenizer())
    document = Document(
        filename="example.txt",
        file_type="txt",
        content="alpha beta gamma delta",
    )

    chunks = chunk_document(
        document,
        chunk_size=2,
        chunk_overlap=0,
        tokenizer=tokenizer,
    )

    assert [chunk.content for chunk in chunks] == ["alpha beta", "gamma delta"]
    assert all(chunk.tokenizer.startswith("huggingface:") for chunk in chunks)