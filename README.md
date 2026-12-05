# KnowledgePilot AI

KnowledgePilot AI is a technical knowledge assistant built around a retrieval-augmented generation (RAG) architecture. The project is being developed as a production-oriented learning system, with emphasis on reliable document ingestion, retrieval quality, evidence traceability, evaluation, and operational behavior.

## Project goals

- Ingest technical documents in common formats.
- Retrieve relevant evidence across a document collection.
- Answer questions with source and page references where available.
- Compare information across documents and maintain multi-turn context.
- Abstain when the indexed evidence does not support a reliable answer.
- Evaluate retrieval and answer quality before optimizing for latency or scale.

## Current status

**Module 1 — document ingestion foundation**

Implemented loaders for PDF, DOCX, TXT, and HTML. Each loader produces a shared Pydantic `Document` model. Text normalization preserves technical formatting, and the tokenizer-aware chunker emits provenance-aware `Chunk` records. A BGE embedding adapter and Qdrant vector-store adapter now provide the first dense indexing and search path.

The current embedding baseline is `BAAI/bge-small-en-v1.5` for English technical content. It produces 384-dimensional vectors and has a 512-token maximum sequence length. Model-specific tokenization, dense embedding, Qdrant indexing, citation-ready dense retrieval, an in-process BM25 lexical index, and Reciprocal Rank Fusion (RRF) hybrid retrieval are implemented. Cross-encoder reranking, answer generation, persistent lexical indexing, and production authorization are not yet implemented.

## Repository structure

```text
backend/
  ingestion/
    loaders/        # Format-specific document loaders
    chunking/       # Token spans, chunk schema, and overlap-aware splitting
    embedding/      # Sentence Transformers encoder and embedding pipeline
    normalization/  # Conservative text normalization
    schema.py       # Shared Document model
    pipeline.py     # File-type router
  vectorstore/      # Qdrant collection, upsert, and search adapter
  retrieval/        # Dense, BM25, RRF, and hybrid retrieval components
data/
  raw/              # Local source documents (git-ignored)
  processed/        # Local processed data (git-ignored)
  qdrant/           # Local Qdrant storage (git-ignored)
experiments/
  chunking/         # Chunk-size experiments
  embedding/        # Dense retrieval experiments
  retrieval/        # Dense vs. BM25 vs. hybrid RRF evaluation
docs/
  learning-notes/   # Engineering notes and experiments
tests/
  unit/ingestion/   # Ingestion and indexing unit tests
  unit/retrieval/   # Retrieval service unit tests
requirements.txt
```

## Local setup

Python 3.13 was used for the current development environment. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Select `.venv/bin/python` as the interpreter in VS Code.

## Ingestion, normalization, and chunking example

```python
from backend.ingestion.pipeline import ingest_document
from backend.ingestion.normalization import normalize_document
from backend.ingestion.chunking import chunk_document

documents = ingest_document("data/raw/technical-guide.pdf")
chunks = [
    chunk
    for document in documents
    for chunk in chunk_document(normalize_document(document))
]
```

The generic chunker defaults to 400 units with 60 units of overlap. For embedding, use `encoder.tokenizer` so those units are actual BGE subword tokens rather than regex approximations.

## Chunking experiment

Run the reproducible size/overlap experiment from the repository root:

```bash
python -m experiments.chunking.run_benchmark
```

The script writes a Markdown report and raw JSON results under `experiments/chunking/`. Its fixed corpus combines implementation files with a longer technical-guide fixture. The benchmark is a small BM25 lexical sanity-check, not a semantic retrieval evaluation.

## Embeddings and Qdrant

The current baseline uses `BAAI/bge-small-en-v1.5` through Sentence Transformers. Document passages are embedded without a prefix; short search queries use BGE's retrieval instruction. Embeddings are L2-normalized, and the encoder rejects text that exceeds the model's maximum sequence length rather than silently truncating it.

Install the dependencies with `pip install -r requirements.txt`. The requirements file selects the official CPU-only PyTorch wheel for this Ubuntu development environment.

Run the dense retrieval experiment with Qdrant's in-memory mode:

```bash
python -m experiments.embedding.run_dense_retrieval
python -m experiments.retrieval.run_hybrid_benchmark
```

To use a local Qdrant server instead:

```bash
cp .env.example .env
mkdir -p data/qdrant
docker run -d --name knowledgepilot-qdrant --restart unless-stopped \
  -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  -v "$PWD/data/qdrant:/qdrant/storage" qdrant/qdrant:v1.20.3
set -a && source .env && set +a
python -m experiments.embedding.run_dense_retrieval
```

The service binds to localhost only and persists data under the ignored `data/qdrant/` directory. Stop it with `docker stop knowledgepilot-qdrant` and resume it with `docker start knowledgepilot-qdrant`. The dense experiment writes its report and raw metrics under `experiments/embedding/`.

The initial six-document, nine-query smoke run indexed 15 chunks and achieved Hit@5 of 0.556 (MRR@5 0.233). This validates the integration path, not production relevance; the corpus and evaluation set are intentionally small.

## Hybrid retrieval: BM25 + dense + RRF

The retrieval package has three independent parts:

- `DenseRetriever` uses BGE query embeddings and Qdrant cosine similarity.
- `BM25Retriever` uses an in-process Okapi BM25 index over the same provenance-aware `Chunk` records. It case-folds lexical terms while retaining technical identifiers, applies document/file-type filters, and omits zero-overlap results.
- `HybridRetriever` requests candidate lists from both branches and combines the ranked lists with Reciprocal Rank Fusion (RRF). RRF uses rank positions, not raw cosine and BM25 scores. The resulting `RetrievalHit.score_type` is `rrf`; dense and lexical scores are labeled `cosine` and `bm25` respectively.

The current BM25 implementation is a learning and evaluation baseline: its inverted statistics live in process memory and are built from a supplied chunk collection. It is not a persistent, horizontally shared lexical index. For a larger deployment, move lexical retrieval to a persistent search backend or Qdrant sparse vectors and keep the lexical index synchronized with document indexing and deletion. Do not rebuild the full in-memory BM25 index per request.

Run the controlled comparison:

```bash
python -m experiments.retrieval.run_hybrid_benchmark
```

This experiment uses the same six source documents, 15 BGE-tokenized chunks, and nine labeled questions for Dense-only, BM25-only, and Hybrid-RRF. The latest local run is recorded in `experiments/retrieval/hybrid_results.md` and `hybrid_results.json`. It produced Hit@5 of 0.556 for all three methods; MRR@5 was 0.233 for dense, 0.417 for BM25, and 0.343 for hybrid. On this tiny corpus, hybrid improves ranking over dense but does not beat BM25. Treat the figures as an integration comparison, not a production benchmark.

## Dense retrieval service

`backend/retrieval/` provides a dense retrieval service that connects the query encoder to Qdrant and converts raw vector results into validated, citation-ready `RetrievalHit` records. It returns evidence only; LLM answer generation is deliberately a separate stage.

```python
from backend.ingestion.embedding import (
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
)
from backend.retrieval import DenseRetriever, RetrievalRequest

encoder = SentenceTransformerEncoder(
    query_instruction=DEFAULT_QUERY_INSTRUCTION,
)
retriever = DenseRetriever(encoder, vector_store)  # configured QdrantVectorStore

# The API/service layer must obtain this allow-list from authorization logic.
request = RetrievalRequest(
    query="How does the service refresh an expired access token?",
    top_k=5,
    document_ids=authorized_document_ids,
)
response = retriever.retrieve(request)
for hit in response.results:
    print(hit.rank, hit.citation, hit.score, hit.text)
```

The service supports document-ID and file-type filters, top-k limits, and an optional Qdrant score cutoff. An explicit empty filter list returns no results (fail closed). `document_ids=None` means unrestricted at the retrieval layer; production API code must pass a server-derived per-user/per-tenant allow-list and must never trust document IDs supplied directly by the client as proof of access. Qdrant similarity scores are ranking signals, not calibrated relevance probabilities; tune cutoffs on labeled evaluation queries.

## Retrieval roadmap

The next retrieval improvements are intentionally separate experiments:

1. **Cross-encoder reranking:** re-score a bounded hybrid candidate set with FlashRank or a BGE reranker.
2. **Expanded evaluation:** compare dense, BM25, hybrid, and hybrid-plus-reranker on a larger held-out set using Recall/Hit@K, MRR, nDCG, and latency.
3. **Persistent lexical indexing:** replace the in-process BM25 prototype with a persistent search backend or Qdrant sparse vectors, then verify update/deletion synchronization.

Keeping these stages separate makes it possible to measure whether each one improves retrieval quality enough to justify its latency and operational cost.

## Quality checks

```bash
python -m pip check
python -m pytest -v
ruff check backend tests experiments
python -m compileall backend tests experiments
python -m experiments.chunking.run_benchmark
python -m experiments.embedding.run_dense_retrieval
```

## Design boundaries

The ingestion layer is intentionally independent of LangChain, LangGraph, embedding providers, and vector databases. Its responsibility is to turn supported source files into validated, format-neutral document records. Chunking, indexing, retrieval, orchestration, and answer generation will be added as separate stages so each can be tested and evaluated independently.

## Known limitations

- PDF extraction currently handles text-based PDFs; scanned pages need OCR.
- DOCX extraction currently reads paragraphs, not tables, headers, or footers.
- TXT and HTML loaders currently assume UTF-8 input.
- Empty pages or documents may be skipped.
- Authorization, tenant isolation, upload limits, and hostile-file defenses must be implemented at the API boundary before accepting untrusted uploads in a deployed service.

## Development approach

Build a modular monolith first, preserve source metadata through every transformation, and measure quality before introducing infrastructure complexity. See `docs/learning-notes/module-01.md` for the current ingestion design and verification notes.
