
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

Implemented loaders for PDF, DOCX, TXT, and HTML. Each loader produces a shared Pydantic `Document` model. PDF page numbers are retained; HTML title metadata is captured; unsupported formats and missing paths are rejected.

Scanned-PDF OCR, table extraction, advanced normalization, chunking, embeddings, vector indexing, retrieval, and generation are not yet implemented.

## Repository structure

```text
backend/
  ingestion/
    loaders/        # Format-specific document loaders
    chunking/       # Reserved for chunking implementation
    normalization/  # Reserved for text normalization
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