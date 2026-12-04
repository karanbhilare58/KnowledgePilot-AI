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

The current embedding baseline is `BAAI/bge-small-en-v1.5` for English technical content. It produces 384-dimensional vectors and has a 512-token maximum sequence length. Model-specific tokenization, dense embedding, and Qdrant indexing are implemented; scanned-PDF OCR, robust table extraction, hybrid retrieval, reranking, answer generation, and production authorization are not yet implemented.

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
data/
  raw/              # Local source documents (git-ignored)
  processed/        # Local processed data (git-ignored)
  qdrant/           # Local Qdrant storage (git-ignored)
experiments/
  chunking/         # Chunk-size experiments
  embedding/        # Dense retrieval experiments
docs/
  learning-notes/   # Engineering notes and experiments
tests/
  unit/ingestion/   # Ingestion unit tests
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
