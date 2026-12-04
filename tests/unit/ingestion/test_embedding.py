import pytest

from backend.ingestion.chunking import chunk_document
from backend.ingestion.embedding.pipeline import embed_and_upsert_chunks
from backend.ingestion.schema import Document


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]


class FakeVectorStore:
    def __init__(self):
        self.upserts = []

    def upsert(self, chunks, vectors):
        self.upserts.append((list(chunks), list(vectors)))


def test_embedding_pipeline_batches_and_upserts_all_chunks():
    document = Document(
        filename="notes.txt",
        file_type="txt",
        content="one two three four five six",
    )
    chunks = chunk_document(document, chunk_size=2, chunk_overlap=0)
    encoder = FakeEncoder()
    store = FakeVectorStore()

    submitted = embed_and_upsert_chunks(
        chunks,
        encoder,
        store,
        batch_size=2,
    )

    assert submitted == len(chunks)
    assert [len(batch[0]) for batch in store.upserts] == [2, 1]
    assert len(encoder.calls) == 2


def test_embedding_pipeline_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        embed_and_upsert_chunks([], FakeEncoder(), FakeVectorStore(), batch_size=0)


def test_embedding_pipeline_rejects_encoder_output_mismatch():
    class BrokenEncoder:
        def embed_documents(self, texts):
            return []

    document = Document(
        filename="notes.txt",
        file_type="txt",
        content="one two",
    )
    chunks = chunk_document(document, chunk_size=2, chunk_overlap=0)

    with pytest.raises(RuntimeError, match="different number"):
        embed_and_upsert_chunks(chunks, BrokenEncoder(), FakeVectorStore())