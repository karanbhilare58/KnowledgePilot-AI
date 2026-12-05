"""FlashRank adapter for query-passage relevance scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


class FlashRankReranker:
    """Score candidate passages with a FlashRank cross-encoder model.

    FlashRank loads an ONNX cross-encoder and executes inference on CPU. The
    library is imported only when this adapter is instantiated, so users of
    dense/BM25 retrieval do not need to load a reranker model.
    """

    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        *,
        cache_dir: str | None = None,
        max_length: int = 512,
        ranker: Any | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero")

        if ranker is None:
            try:
                from flashrank import Ranker
            except ImportError as exc:  # pragma: no cover - environment-specific
                raise RuntimeError(
                    "FlashRank is required for cross-encoder reranking. "
                    "Install it with `python -m pip install flashrank`."
                ) from exc

            ranker_options: dict[str, Any] = {
                "model_name": model_name,
                "max_length": max_length,
            }
            if cache_dir is not None:
                ranker_options["cache_dir"] = cache_dir
            ranker = Ranker(**ranker_options)

        self.model_name = model_name
        self.max_length = max_length
        self._ranker = ranker

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return cross-encoder relevance scores aligned to input passage order."""

        if not query.strip():
            raise ValueError("query cannot be empty")
        if any(not isinstance(passage, str) or not passage.strip() for passage in passages):
            raise ValueError("passages cannot contain empty or non-string values")
        if not passages:
            return []

        try:
            from flashrank import RerankRequest
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise RuntimeError("FlashRank is required to score passages") from exc

        flashrank_passages = [
            {
                "id": index,
                "text": passage,
                "meta": {"candidate_index": index},
            }
            for index, passage in enumerate(passages)
        ]
        results = self._ranker.rerank(
            RerankRequest(query=query, passages=flashrank_passages)
        )

        scores: list[float | None] = [None] * len(passages)
        for result in results:
            index = result.get("id")
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("FlashRank returned a non-integer candidate ID")
            if not 0 <= index < len(passages):
                raise RuntimeError(f"FlashRank returned unknown candidate ID {index}")
            if scores[index] is not None:
                raise RuntimeError(f"FlashRank returned candidate ID {index} twice")

            score = float(result["score"])
            if not math.isfinite(score):
                raise RuntimeError("FlashRank returned a non-finite relevance score")
            scores[index] = score

        if any(score is None for score in scores):
            raise RuntimeError("FlashRank did not return a score for every candidate")

        return [float(score) for score in scores]