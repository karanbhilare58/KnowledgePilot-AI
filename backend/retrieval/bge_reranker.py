"""Hugging Face adapter for the BGE sequence-classification reranker."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


class BGEReranker:
    """Score query-passage pairs with ``BAAI/bge-reranker-base``.

    Unlike embedding models, this cross-encoder consumes both sides of each
    pair in the same forward pass and returns a relevance logit. The class
    uses the already-installed PyTorch/Transformers stack and batches pairs to
    bound CPU memory usage.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = 512,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero")
        if (tokenizer is None) != (model is None):
            raise ValueError("tokenizer and model must be injected together")

        if tokenizer is None or model is None:
            try:
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )
            except ImportError as exc:  # pragma: no cover - environment-specific
                raise RuntimeError(
                    "Transformers is required for BGE reranking. Install it with "
                    "`python -m pip install sentence-transformers`."
                ) from exc

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.model = model.to(device)
        self.model.eval()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return BGE relevance logits aligned to passage input order."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if any(not isinstance(passage, str) or not passage.strip() for passage in passages):
            raise ValueError("passages cannot contain empty or non-string values")
        if not passages:
            return []

        try:
            import torch
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise RuntimeError("PyTorch is required for BGE reranking") from exc

        all_scores: list[float] = []
        for offset in range(0, len(passages), self.batch_size):
            passage_batch = passages[offset : offset + self.batch_size]
            pairs = [[query, passage] for passage in passage_batch]
            encoded = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=self.max_length,
            )
            encoded = {
                name: tensor.to(self.device)
                for name, tensor in encoded.items()
            }

            with torch.inference_mode():
                output = self.model(**encoded, return_dict=True)
                batch_scores = output.logits.view(-1).float().cpu().tolist()

            if len(batch_scores) != len(passage_batch):
                raise RuntimeError(
                    "BGE reranker must return exactly one relevance score "
                    "per query-passage pair"
                )
            if any(not math.isfinite(float(score)) for score in batch_scores):
                raise RuntimeError("BGE reranker returned a non-finite relevance score")
            all_scores.extend(float(score) for score in batch_scores)

        return all_scores