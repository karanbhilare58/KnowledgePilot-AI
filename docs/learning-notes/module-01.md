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

## Task 03 — Model-specific tokenization, embeddings, and vector indexing

### Embedding model baseline

The first local baseline is `BAAI/bge-small-en-v1.5`, loaded through Sentence Transformers on CPU. It is an English embedding model with a 384-dimensional output and a 512-token sequence limit. The model card recommends adding the retrieval instruction `Represent this sentence for searching relevant passages: ` to short search queries, but not to document passages. The adapter follows that convention and normalizes output vectors for cosine similarity.

This is a practical, replaceable baseline for English technical documents—not a final architecture decision. If the corpus becomes multilingual or requires longer context, evaluate a model designed for those requirements and re-run the tokenizer, chunking, latency, and retrieval experiments.

### Model-specific tokenizer

`HuggingFaceTokenizer` wraps a Hugging Face **fast tokenizer** and uses `offset_mapping` to return true model-token spans with character offsets. The chunker can now use the selected embedding model's tokenizer rather than the regex approximation. The experiment uses 400 BGE token spans with 60-token overlap.

The model adds its own special tokens during encoding. `SentenceTransformerEncoder` counts the final model input, including special tokens, and rejects any text that exceeds the model's sequence limit instead of relying on silent truncation. `Chunk.token_count` stores content tokens from the selected tokenizer; the separate encoder check includes special tokens.

### Embedding adapter

`backend/ingestion/embedding/encoder.py` provides `SentenceTransformerEncoder` with:

- `embed_documents`: embeds passages without a query instruction.
- `embed_queries`: optionally prefixes short search queries with the BGE retrieval instruction.
- Model name, vector dimension, maximum sequence length, and tokenizer access.
- Batched inference and L2-normalized `float32` vectors.
- Explicit input-length validation before model inference.

The model is loaded only when the encoder is instantiated, so unit tests do not download weights. Model weights are cached outside the repository and must not be committed.

### Qdrant adapter

`backend/vectorstore/qdrant_store.py` implements the first dense vector-store adapter. It creates or validates a single-vector cosine collection using the embedding dimension, upserts chunk vectors with JSON payloads, retrieves nearest neighbors, and deletes all points belonging to a document before re-indexing it.

The Qdrant point ID is a deterministic UUID derived from the chunk's SHA-256 ID because Qdrant point IDs use integer or UUID identifiers. The full chunk ID remains in the payload. Each payload carries chunk text, document ID, filename, file type, page number, chunk index, character offsets, token count, tokenizer identity, and metadata.

`QdrantClient(':memory:')` is used by default for a disposable local experiment and unit tests. `compose.yaml` defines a pinned local Qdrant service on loopback ports 6333/6334 with storage in the ignored `data/qdrant/` directory. Set `QDRANT_URL=http://localhost:6333` to use that server. The local Docker service has no authentication configured and must not be exposed outside the development machine.

### Embedding-to-index pipeline

`embed_and_upsert_chunks` batches chunk text, asks the encoder for vectors, validates the number of vectors returned, and upserts chunks and vectors together. This keeps embedding inference independent from the Qdrant adapter and avoids one network write per chunk.

### Reproducible dense retrieval experiment

Run `python -m experiments.embedding.run_dense_retrieval`. The script loads the same fixed corpus and labeled queries as the earlier chunking experiment, chunks with the actual BGE tokenizer, verifies the model token limit, embeds passages, indexes them in Qdrant, and searches each query. It reports Hit@1/3/5 and MRR@5 using strict evidence-span containment.

This experiment is a pipeline smoke test on a small corpus, not a production retrieval benchmark. Do not compare its metrics directly to the earlier BM25 report as if they were a controlled head-to-head model comparison: the retriever and query preprocessing differ. A representative held-out technical-document dataset is still needed before tuning production settings.

### Operational boundaries

- Qdrant server mode requires authentication, network policy, backups, retention, and tenant-aware authorization before production use.
- Re-indexing should delete or replace all chunks for a document; otherwise stale chunks may remain after a source file changes.
- The demo uses stable IDs for its fixed source paths and deletes each document's old points before upserting the current chunks.
- The local embedding model is CPU-only in this development setup. GPU acceleration is a separate environment choice and should not be installed unless the machine actually has a supported GPU.

### Experiment 01 — BGE dense retrieval on the local Qdrant server

The model weights were downloaded once and cached outside the repository. The experiment was then run against the Docker Qdrant server at `127.0.0.1:6333`.

| Measurement | Result |
|---|---:|
| Source documents | 6 |
| Chunks indexed | 15 |
| Embedding dimensions | 384 |
| Mean actual model tokens per chunk (including special tokens) | 321.5 |
| Maximum actual model tokens per chunk | 402 |
| Queries | 9 |
| Hit@1 | 0.111 |
| Hit@3 | 0.222 |
| Hit@5 | 0.556 |
| MRR@5 | 0.233 |

The Qdrant collection is healthy and stores 15 points with 384-dimensional cosine vectors. The full report is `experiments/embedding/results.md`; raw per-query scores are in `experiments/embedding/results.json`.

The result is a **successful end-to-end integration test**, not strong retrieval performance. Only five of nine labeled evidence spans appeared in the top five results. The small code-heavy corpus and strict full-evidence containment criterion are major limitations. Next retrieval work should build a better representative query set, test a larger technical-document corpus, add lexical/hybrid retrieval, and evaluate reranking rather than tuning the embedding model from these nine questions alone.
