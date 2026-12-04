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

## Task 02 — Text normalization and chunking

### Text normalization

`backend/ingestion/normalization/text_normalizer.py` provides `normalize_text` and `normalize_document`.

The normalizer applies Unicode NFC normalization, converts CRLF/CR line endings to LF, removes NUL characters, trims trailing whitespace on non-empty lines, collapses repeated blank lines, and removes blank lines at the text boundaries. It deliberately preserves letter case, punctuation, and indentation because these can be significant in code, commands, paths, identifiers, and configuration files. `normalize_document` returns a Pydantic model copy and leaves the input object unchanged.

### Tokenization contract

`backend/ingestion/chunking/tokenizer.py` defines a `Tokenizer` protocol and `TokenSpan` with half-open character offsets. `RegexTokenizer` is the initial deterministic implementation. It treats Unicode word-like runs and individual punctuation marks as units.

**Important:** these regex units are not model subword tokens. The tokenizer name is stored on every `Chunk` so downstream evaluation can identify how `token_count` was calculated. When the embedding model is selected, add an adapter for its exact tokenizer and compare the chunk distributions again. Do not use the current counts as proof that a chunk fits a model's context window.

### Chunking contract

`backend/ingestion/chunking/chunker.py` implements `chunk_document` with these defaults:

- `chunk_size=400` tokenizer units.
- `chunk_overlap=60` tokenizer units.
- Each chunk records its index, tokenizer name, token-unit count, and half-open character offsets into the source document.
- Each chunk preserves `document_id`, filename, file type, page number, and a copy of source metadata.
- Chunk IDs are deterministic for the same source document ID, chunk settings, and resulting content.
- Empty or whitespace-only content produces no chunks. Invalid chunk sizes or overlap settings raise `ValueError`.

The chunker's boundary logic slices the original document text using token offsets. It therefore retains punctuation and whitespace between token spans rather than reconstructing text from token strings. The current chunker works on each `Document` record independently; because the PDF loader emits one record per page, page-level citations are preserved and chunks do not cross PDF page boundaries.

### Validation added

The new unit tests cover Unicode and line-ending normalization, preservation of code-like formatting, non-mutating document normalization, overlap behavior, character offsets, source provenance, deterministic IDs, empty documents, invalid settings, and tokenizer identification.

Current verification: **18 tests passed** across loaders, normalization, and chunking; `pip check`, Ruff, and `compileall` also pass when run with the project `.venv` interpreter.

### Experiments to run before adopting production settings

1. Compare 200/30, 400/60, and 700/100 chunk configurations on a representative technical-document corpus.
2. Replace the regex tokenizer with the selected embedding model's tokenizer and measure the actual token-count distribution.
3. Evaluate retrieval recall and citation accuracy, not just chunk sizes. Smaller chunks can improve precision but may remove needed context; larger chunks can preserve context but dilute retrieval relevance.
4. Test code-heavy, table-heavy, scanned, and multi-column PDFs separately. Text extraction quality is upstream of chunking quality.

### Experiment 01 — repository-corpus lexical baseline

Run with `python -m experiments.chunking.run_benchmark`. The script reads five implementation files plus the fixed long technical-guide fixture under `experiments/chunking/corpus/`, along with manually labeled evidence spans in `experiments/chunking/benchmark_config.json`. It chunks them with the current regex tokenizer and ranks chunks using a small BM25 implementation. The corpus deliberately excludes the README and this learning note to avoid making the benchmark self-referential.

The questions are phrased as natural-language requests. A retrieved chunk counts as a hit only when it fully contains the gold evidence string from the expected source file. This strict rule is reproducible but not a substitute for human relevance judgments; lexical BM25 also does not measure semantic retrieval.

| Size / overlap | Chunks | Mean units | Duplicate units overhead | Hit@5 | MRR@5 |
|---:|---:|---:|---:|---:|---:|
| 200 / 30 | 21 | 175.9 | 13.9% | 0.556 | 0.272 |
| 400 / 60 | 12 | 300.2 | 11.1% | 0.444 | 0.259 |
| 700 / 100 | 8 | 430.4 | 6.2% | 0.778 | 0.313 |

On this small corpus, 700/100 has the highest Hit@5 and MRR@5 as well as the lowest duplication overhead; it is **not** a production winner. The benchmark has only six source documents and nine manually written questions. BM25 still misses multiple questions, especially those requiring a conceptual match to code identifiers. This demonstrates the limitation of lexical overlap for code-oriented retrieval. The results are useful for validating the experiment harness, not for claiming a universally best chunk size.

Raw machine-readable results are in `experiments/chunking/results.json`; the formatted report is `experiments/chunking/results.md`. Re-run the script after changing corpus files, evidence labels, or chunk parameters so reports do not become stale.
