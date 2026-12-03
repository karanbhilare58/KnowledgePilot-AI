
# Module 01 — Document Ingestion Foundation

## Objective

Convert supported source files into one shared representation so downstream normalization, chunking, embedding, and retrieval stages do not need format-specific logic.

## Data contract

`backend/ingestion/schema.py` defines a Pydantic `Document` model with:

| Field | Purpose |
|---|---|
| `document_id` | Unique identifier generated for each emitted document record |
| `filename` | Original source filename |
| `file_type` | Normalized source format identifier |
| `content` | Extracted text |
| `page_number` | One-based PDF page number; `None` for other formats currently |
| `metadata` | Additional source attributes such as path, total PDF pages, or HTML title |

For PDFs, one record is emitted per non-empty page. DOCX, TXT, and HTML currently emit one record per non-empty file.

## Processing flow

```text
Input path
   |
   v
Validate that path exists
   |
   v
Resolve extension (case-insensitive)
   |
   v
Select format-specific loader
   |
   v
Extract text + source metadata
   |
   v
Validate with Pydantic Document
   |
   v
Return list[Document]
```

## Loader behavior

- **PDF:** Uses PyMuPDF (`pymupdf`), extracts text page by page, records one-based page numbers and total page count, and skips pages with no extractable text.
- **DOCX:** Uses `python-docx` to extract non-empty paragraphs and joins them with newline separators.
- **TXT:** Reads UTF-8 text.
- **HTML:** Uses BeautifulSoup with the `lxml` parser, removes `script`, `style`, and `noscript` elements, extracts visible text, and records the page title when present.

`pipeline.py` routes `.pdf`, `.docx`, `.txt`, `.html`, and `.htm` extensions to the respective loader. Unsupported extensions raise `ValueError`; missing paths raise `FileNotFoundError`.

## Validation performed

The unit suite currently covers successful TXT, PDF, DOCX, and HTML ingestion, unsupported extensions, and missing files. Latest local verification using the project virtual environment:

- `python -m pip check` — passed.
- `python -m pytest -v` — 6 passed.
- `ruff check backend tests` — passed.
- `python -m compileall backend tests` — passed.

Use `.venv/bin/python` or activate `.venv` before running checks. The VS Code command bridge may otherwise resolve Anaconda's interpreter if its shell environment differs from the integrated terminal.

## Deliberate exclusions

No chunking, embeddings, vector database, LLM calls, LangChain, or LangGraph are part of this module. Keeping ingestion independent makes parsing errors easier to isolate and lets alternative retrieval or orchestration implementations reuse the same document contract.

## Known gaps and next experiments

1. Add directory rejection and a typed `list[Document]` return annotation to the router.
2. Decide whether to preserve empty PDF pages and explicit page-level extraction diagnostics.
3. Add DOCX tables, headers, and footers with tests for reading order.
4. Add encoding detection or a documented strict UTF-8 policy for TXT and HTML.
5. Add malformed, encrypted, oversized, and scanned-PDF test fixtures; OCR should be a separate optional stage.
6. Add upload-size limits, content-type/signature checks, safe temporary-file handling, and authorization at the API boundary before exposing ingestion to untrusted users.

## Key engineering principle

Preserve provenance at ingestion time. Once text has been split, embedded, or merged, reconstructing its original filename and page location is difficult and error-prone. Source identity and location should travel with every downstream chunk.