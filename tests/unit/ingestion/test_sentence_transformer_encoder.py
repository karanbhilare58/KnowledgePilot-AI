import re
import sys
import types

import numpy as np
import pytest

from backend.ingestion.embedding.encoder import SentenceTransformerEncoder


class FakeModelTokenizer:
    is_fast = True
    name_or_path = "fake-model-tokenizer"

    def __call__(
        self,
        text,
        *,
        add_special_tokens,
        return_offsets_mapping=False,
        truncation=False,
    ):
        matches = list(re.finditer(r"\w+|[^\w\s]", text))
        input_ids = list(range(len(matches)))
        if add_special_tokens:
            input_ids = [101, *input_ids, 102]
        output = {"input_ids": input_ids}
        if return_offsets_mapping:
            output["offset_mapping"] = [
                (match.start(), match.end()) for match in matches
            ]
        return output

    def num_special_tokens_to_add(self, pair=False):
        return 2


class FakeSentenceTransformer:
    def __init__(self, model_name, device):
        self.model_name = model_name
        self.device = device
        self.tokenizer = FakeModelTokenizer()
        self.max_seq_length = 6
        self.encoded_texts = []
        self.last_encode_kwargs = {}

    def get_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        self.encoded_texts.extend(texts)
        self.last_encode_kwargs = kwargs
        vectors = np.array([[3.0, 4.0, 0.0] for _ in texts], dtype=np.float32)
        if kwargs.get("normalize_embeddings"):
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    created_models = []

    def factory(model_name, device):
        model = FakeSentenceTransformer(model_name, device)
        created_models.append(model)
        return model

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = factory
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return created_models


def test_encoder_returns_normalized_vectors_and_model_metadata(
    fake_sentence_transformers,
):
    encoder = SentenceTransformerEncoder(
        model_name="test-model",
        device="cpu",
        query_instruction=None,
    )

    vectors = encoder.embed_documents(["one short passage", "another passage"])

    assert encoder.dimension == 3
    assert encoder.max_sequence_length == 6
    assert len(vectors) == 2
    assert vectors[0] == pytest.approx([0.6, 0.8, 0.0])
    assert fake_sentence_transformers[0].last_encode_kwargs["normalize_embeddings"]


def test_encoder_adds_query_instruction_only_to_queries(
    fake_sentence_transformers,
):
    encoder = SentenceTransformerEncoder(
        model_name="test-model",
        query_instruction="Search: ",
    )

    encoder.embed_documents(["retrieval passage"])
    encoder.embed_queries(["find information"])

    assert fake_sentence_transformers[0].encoded_texts == [
        "retrieval passage",
        "Search: find information",
    ]


def test_encoder_counts_query_instruction_and_special_tokens_in_query_budget(
    fake_sentence_transformers,
):
    encoder = SentenceTransformerEncoder(
        model_name="test-model",
        query_instruction="Search: ",
    )

    assert encoder.max_query_tokens == 6
    assert encoder.count_query_tokens("one two") == 6
    assert encoder.count_query_tokens("one two three four") == 8


def test_encoder_rejects_text_exceeding_model_sequence_length(
    fake_sentence_transformers,
):
    encoder = SentenceTransformerEncoder(
        model_name="test-model",
        query_instruction=None,
    )

    with pytest.raises(ValueError, match="exceeding test-model's maximum"):
        encoder.embed_documents(["one two three four five"])


def test_encoder_accepts_empty_batches_without_calling_model(
    fake_sentence_transformers,
):
    encoder = SentenceTransformerEncoder(model_name="test-model")

    assert encoder.embed_documents([]) == []
    assert fake_sentence_transformers[0].encoded_texts == []