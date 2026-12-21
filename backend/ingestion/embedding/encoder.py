"""Model-backed text embedding adapter."""

from collections.abc import Sequence

from backend.ingestion.chunking.tokenizer import HuggingFaceTokenizer

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


class SentenceTransformerEncoder:
    """Create normalized dense embeddings using Sentence Transformers.

    The model and tokenizer are loaded lazily at construction time. Text is
    rejected when it exceeds the model's input limit instead of being silently
    truncated by the underlying transformer tokenizer.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
        batch_size: int = 32,
        query_instruction: str | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise RuntimeError(
                "sentence-transformers is required. Install it in the project "
                "environment before loading an embedding model."
            ) from exc

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._model = SentenceTransformer(model_name, device=device)
        if hasattr(self._model, "get_embedding_dimension"):
            self.dimension = int(self._model.get_embedding_dimension())
        else:  # Compatibility with older Sentence Transformers releases.
            self.dimension = int(self._model.get_sentence_embedding_dimension())
        self.max_sequence_length = int(self._model.max_seq_length)
        self.tokenizer = HuggingFaceTokenizer(
            self._model.tokenizer,
            model_name=model_name,
        )

    def count_query_tokens(self, query: str) -> int:
        """Count the exact query text sent to the model, including its prefix."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        text = f"{self.query_instruction or ''}{query}"
        return self.count_model_tokens(text, include_special_tokens=True)

    @property
    def max_query_tokens(self) -> int:
        """Maximum tokenizer tokens available to an encoded search query."""

        return self.max_sequence_length

    def count_model_tokens(self, text: str, include_special_tokens: bool = True) -> int:
        """Count actual model tokenizer tokens, including special tokens by default."""

        return len(
            self._model.tokenizer(
                text,
                add_special_tokens=include_special_tokens,
                truncation=False,
            )["input_ids"]
        )

    def _validate_texts(self, texts: Sequence[str]) -> None:
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Text at index {index} is empty or not a string")
            token_count = self.count_model_tokens(text, include_special_tokens=True)
            if token_count > self.max_sequence_length:
                raise ValueError(
                    f"Text at index {index} has {token_count} model tokens, "
                    f"exceeding {self.model_name}'s maximum of "
                    f"{self.max_sequence_length}. Re-chunk it with the model tokenizer."
                )

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        self._validate_texts(texts)
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise RuntimeError(
                "Embedding model returned an unexpected vector shape: "
                f"{getattr(vectors, 'shape', None)}"
            )

        return vectors.astype("float32").tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode document chunks as L2-normalized vectors."""

        return self._encode(texts)

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Encode search queries, optionally applying the model's query prefix."""

        if self.query_instruction is None:
            return self._encode(queries)
        return self._encode(
            [f"{self.query_instruction}{query}" for query in queries]
        )