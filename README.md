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

Implemented loaders for PDF, DOCX, TXT, and HTML. Each loader produces a shared Pydantic `Document` model. Text normalization preserves technical formatting, and an overlapping chunker emits provenance-aware `Chunk` records.

Scanned-PDF OCR, table extraction, model-specific tokenization, embeddings, vector indexing, retrieval, and generation are not yet implemented. The current regex tokenizer is a deterministic lexical baseline, not a substitute for the eventual embedding-model tokenizer.

## Repository structure

```text
backend/
  ingestion/
    loaders/        # Format-specific document loaders
    chunking/       # Token spans, chunk schema, and overlap-aware splitting
    normalization/  # Conservative text normalization
    schema.py       # Shared Document model
    pipeline.py     # File-type router
data/
  raw/              # Local source documents (git-ignored)
  processed/        # Local processed data (git-ignored)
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

The default chunker uses 400 regex-tokenizer units with 60 units of overlap. These are development defaults, not model-token limits; use the exact tokenizer for the selected embedding model before production indexing.

## Chunking experiment

Run the reproducible size/overlap experiment from the repository root:

```bash
python -m experiments.chunking.run_benchmark
```

The script writes a Markdown report and raw JSON results under `experiments/chunking/`. Its fixed corpus combines implementation files with a longer technical-guide fixture. The benchmark is a small BM25 lexical sanity-check, not a semantic retrieval evaluation.

## Quality checks

```bash
python -m pip check
python -m pytest -v
ruff check backend tests
python -m compileall backend tests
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
