# Module 01 — Document Ingestion Foundation

## Objective

Convert supported source files into one shared representation so downstream normalization, chunking, embedding, and retrieval stages do not need format-specific logic.

## Module task tracking

- Task sections 01–12 are recorded as completed.
- Task 13's AI source-grounded audit alternative is complete at the user's request. The separate two-human-reviewer process has not been performed; see the methodology caveat in the Task 13 record.
- This learning note does not define a fixed total task count or formal module exit checklist. The AI-only alternative completes the recorded Task 13 deliverable; human annotation remains a separate follow-up only if required by the project's research or mentor standards.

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

## Task 04 — Dense retrieval service and evidence contracts

### Objective

Turn the low-level Qdrant nearest-neighbor operation into a reusable retrieval service. The service accepts a validated query, asks the existing BGE encoder for one query vector, applies metadata filters in Qdrant, and returns ranked passages with their source information. It does not generate an answer; generation remains a separate concern.

### Request contract

`backend/retrieval/schema.py` defines `RetrievalRequest`:

| Field | Purpose |
|---|---|
| `query` | Required non-empty query, trimmed and limited to 2,000 characters |
| `top_k` | Number of matches requested; defaults to 5 and is limited to 1–50 |
| `document_ids` | Optional document allow-list, intended to be created by server-side authorization |
| `file_types` | Optional source-format filter, normalized to lowercase without a leading dot |
| `score_threshold` | Optional Qdrant similarity cutoff in the cosine-score range `[-1, 1]` |

`None` means no filter was supplied. An explicitly empty document-ID or file-type list returns zero results before embedding or searching. This fail-closed behavior prevents an empty authorization allow-list from accidentally becoming an unrestricted search. The retrieval layer does not implement user authentication: a future API must derive document IDs from the authenticated user's permissions, not trust a browser-supplied list.

### Retrieval flow

```text
Question + server-authorized filters
             |
             v
      Validate request
             |
             v
   Apply BGE query instruction
             |
             v
       Query embedding
             |
             v
     Qdrant dense search
       + metadata filters
       + optional score cutoff
             |
             v
   Map payloads to RetrievalHit
             |
             v
   Ranked evidence + citations
```

### Response and citation contract

`RetrievalHit` includes rank, chunk/document IDs, filename, file type, text, page number when available, chunk index, raw retrieval score, character offsets, metadata, and a display citation. PDF citations use `filename, p. N`; non-PDF citations use the filename without inventing a page number. `RetrievalResponse` carries the normalized query, result count, and ordered hits.

The Qdrant adapter now accepts an optional `score_threshold` and metadata filter. Similarity values are not probabilities and should not be interpreted as confidence without calibration. A threshold is an operating parameter that needs to be tuned using representative relevant and irrelevant examples.

### Design boundaries

- Dense retrieval uses BGE vectors and Qdrant cosine search only in this task.
- BM25 is a separate lexical candidate retriever; its current implementation is in-process and built from a supplied collection of chunks.
- Reciprocal Rank Fusion (RRF) combines dense and lexical rankings without comparing their raw scores directly.
- A cross-encoder reranker can re-score a bounded candidate list after fusion; it should not run over the full corpus.
- The generation layer will consume evidence records and decide whether the evidence is sufficient to answer. Retrieval itself does not claim that a relevant answer exists.

### Validation

The retrieval tests use Qdrant's in-memory mode and a deterministic fake encoder. They cover result ordering, PDF and non-PDF citations, document and file-type filters, empty-filter fail-closed behavior, score thresholds, invalid query/top-k values, and an empty index. The existing dense benchmark now calls `DenseRetriever`, so the same small BGE/Qdrant experiment also exercises the service integration.

The benchmark remains a six-document, nine-query smoke test. It is too small to establish production retrieval quality. The next evaluation set should include paraphrases, exact technical identifiers, multi-document questions, and unanswerable questions, with the same labels used to compare dense, BM25, hybrid, and reranked retrieval.

## Task 05 — BM25 lexical retrieval and hybrid RRF

### Objective

Add a lexical retrieval signal that complements BGE's semantic search, then combine the two ranked candidate lists without comparing incompatible raw scores.

### BM25 lexical retrieval

`backend/retrieval/bm25.py` provides `BM25Index` and `BM25Retriever`.

- The index is built from the same `Chunk` objects used by the dense index.
- Text is tokenized with the project's deterministic regex tokenizer and case-folded. Alphanumeric terms and technical identifiers (including underscore-containing identifiers) are retained; standalone punctuation is ignored.
- The implementation uses Okapi BM25 with `k1=1.5` and `b=0.75` by default. An inverted index maps each term to the chunks containing it, with term frequencies stored in postings. Document frequency and average document length are calculated when the in-memory index is constructed.
- Search visits postings for the query's terms rather than scanning every chunk. `heapq.nsmallest` selects the requested top-K without sorting every positive match.
- Document ID and file-type filters are applied before ranking. A passage with no lexical overlap receives no result rather than being returned as a zero-score filler.
- Results use the same `RetrievalHit` schema as dense retrieval, with `score_type="bm25"` and the same filename/page citation logic.

**Operational limitation:** the BM25 term statistics currently live in process memory. The index must be built from a supplied collection of chunks, and every application worker would otherwise hold its own copy. This is suitable for a local baseline and a small experiment, not a persistent or horizontally shared production index. The production path should use a persistent lexical engine or Qdrant sparse vectors, with explicit index lifecycle and deletion synchronization.

### Reciprocal Rank Fusion

`backend/retrieval/fusion.py` implements RRF:

\[
RRF(d)=\sum_{r\in rankings}\frac{1}{k+rank_r(d)}
\]

The default rank constant is `k=60`. Each retrieval branch contributes based on the position of a chunk in its list. Raw cosine similarity and BM25 scores are deliberately not combined because they have different scales. Duplicate chunk IDs are counted once per input ranking; final ordering is deterministic. Fused hits are labeled `score_type="rrf"`.

### Hybrid orchestration

`backend/retrieval/hybrid.py` implements `HybridRetriever`:

1. Send the same query and document/file-type filters to dense and BM25 retrievers.
2. Request up to `candidate_k=10` candidates from each branch by default (configurable).
3. Fuse both ranked lists with RRF.
4. Return the final requested `top_k` results with the shared provenance and citation contract.

The request's optional `score_threshold` remains dense-specific and is only applied by the dense branch. It is not compared with BM25 or RRF scores. An explicit empty authorization/filter allow-list returns no results before either branch is called.

### Controlled comparison

Run `python -m experiments.retrieval.run_hybrid_benchmark`. All methods use the same normalized six-document corpus, the same 15 BGE-tokenized chunks, the same nine queries, and the same strict gold-evidence-span containment metric.

| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|
| Dense | 0.111 | 0.222 | 0.556 | 0.233 | 23.72 |
| BM25 | 0.333 | 0.444 | 0.556 | 0.417 | 0.17 |
| Hybrid RRF | 0.222 | 0.444 | 0.556 | 0.343 | 23.70 |

On this small sample, BM25 has the best Hit@1, Hit@3, MRR@5, and latency. Hybrid improves MRR@5 over dense (0.343 vs. 0.233) but does not beat BM25 (0.417); all three achieve the same Hit@5. This shows why each retrieval change must be measured rather than assumed to improve quality. The latency is a single local CPU/in-memory run; nine queries are not enough for reliable p95 or capacity claims.

Raw per-query metrics are stored in `experiments/retrieval/hybrid_results.json`; the human-readable report is `experiments/retrieval/hybrid_results.md`.

### Validation

Unit tests cover BM25 term ranking, case-insensitive technical identifiers, no-overlap behavior, document/file-type filters, citation fields, RRF score accumulation and deduplication, hybrid candidate-pool sizing, shared filtering, and empty-allow-list fail-closed behavior. The benchmark evaluates dense, BM25, and hybrid using the same source data and labels.

### Next retrieval experiment

Expand the labeled corpus well beyond six documents and nine questions. Include paraphrases, exact technical identifiers, multi-document questions, unanswerable questions, and human relevance judgments. Then compare dense, BM25, hybrid, and reranked retrieval using the same labels, and evaluate persistent lexical indexing before production deployment.

## Task 06 — Cross-encoder reranking

### Objective

Add a second-stage relevance model after candidate retrieval. Dense search and BM25 are efficient first-stage methods: they search a large collection and return a short candidate list. RRF combines the independent rankings, but it still only uses rank positions. A cross-encoder can then inspect the query and each candidate passage together and produce a more direct query-passage relevance score.

### Why it is a separate stage

An embedding retriever encodes the query and passage separately. Their vectors can be compared quickly against a large index. A cross-encoder instead receives the pair `(query, passage)` together and attends across both texts. This gives it richer pair-specific relevance information, but it must execute once per candidate, so using it across the entire corpus would be expensive. The intended pattern is retrieve many candidates cheaply, then rerank a bounded shortlist.

### Implementation

- `backend/retrieval/reranker.py` provides `FlashRankReranker`, a lazy adapter around FlashRank's CPU/ONNX cross-encoder interface.
- `backend/retrieval/bge_reranker.py` provides `BGEReranker`, a batched Hugging Face adapter around `AutoModelForSequenceClassification` for `BAAI/bge-reranker-base`.
- `backend/retrieval/reranking.py` provides `RerankingRetriever`, which wraps any retriever implementing the shared request/response contract.
- The default model is `ms-marco-MiniLM-L-12-v2`; `ms-marco-TinyBERT-L-2-v2` is a smaller alternative.
- `RERANKER_BACKEND=bge` selects the BGE adapter. It uses the existing PyTorch/Transformers stack and defaults to CPU with batches of eight query-passage pairs.
- The default candidate pool is 20. The reranker receives the original query and the text of every candidate, scores them, sorts by score, and returns the final requested `top_k`.
- The model is loaded when `FlashRankReranker` is constructed, not for every query. FlashRank's Python package is pinned in `requirements.txt` as `flashrank==0.2.10`.
- `max_length=512` is the combined query/passage token limit passed to the reranker. If a passage exceeds the model input length, the backend may truncate it. A much larger value can increase latency; choose a limit based on the actual reranker tokenizer and representative passages.

### Score contract

The reranker's score replaces `RetrievalHit.score` and sets `score_type="reranker"`. It is a model-specific relevance score, not a probability, and must not be compared numerically with cosine similarity, BM25, or RRF scores. `retrieval_score` and `retrieval_rank` preserve the pre-reranking score and rank so the original fusion result remains available for debugging and evaluation. Filename, page, chunk ID, character offsets, and metadata are preserved unchanged.

### Controlled benchmark

Run `.venv/bin/python -m experiments.retrieval.run_reranking_benchmark`. Set `RERANKER_MODEL_NAME=ms-marco-TinyBERT-L-2-v2` to use the smaller FlashRank model, or set `RERANKER_BACKEND=bge RERANKER_DEVICE=cpu BGE_RERANKER_BATCH_SIZE=8` to use BGE. The script uses the same six documents, 15 chunks, nine evidence labels, hybrid branch, and final top-k for before/after comparison. It records a backend/model-specific Markdown and JSON report under `experiments/retrieval/`.

| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|
| Hybrid RRF (MiniLM comparison run) | 0.222 | 0.444 | 0.556 | 0.343 | 16.82 |
| Hybrid + MiniLM-L-12 | 0.111 | 0.444 | 0.556 | 0.269 | 1,875.53 |
| Hybrid RRF (TinyBERT comparison run) | 0.222 | 0.444 | 0.556 | 0.343 | 16.71 |
| Hybrid + TinyBERT-L-2 | 0.111 | 0.444 | 0.444 | 0.241 | 81.96 |
| Hybrid RRF (BGE comparison run) | 0.222 | 0.444 | 0.556 | 0.343 | 32.43 |
| Hybrid + BGE reranker-base | 0.333 | 0.444 | 0.444 | 0.389 | 8,701.18 |

The FlashRank runs show the expected latency/size trade-off: TinyBERT is much faster than MiniLM-L-12 on this CPU. Neither FlashRank model improves MRR@5 over Hybrid RRF. The BGE reranker improves Hit@1 (0.333 vs. 0.222) and MRR@5 (0.389 vs. 0.343), but Hit@5 falls (0.444 vs. 0.556) and mean query latency rises to about 8.7 seconds. This is a mixed result, not a universal improvement. The first BGE model load and smoke-inference command took about 169 seconds including its initial setup/cache work.

There are important caveats. The corpus contains only six small source documents, and nine manually authored questions make each query worth 0.111 Hit@K. The strict label requires the retrieved chunk to fully contain a particular evidence span. The benchmark is an integration and model-comparison smoke test, not a representative estimate of production quality. The MS MARCO rerankers are general web-search models, and their behavior on code-heavy engineering documents may not match a domain-specific reranker.

### Design decision

Keep reranking optional and behind `RerankingRetriever`. Do not enable it as the default production path until a substantially larger technical-document evaluation set shows a quality improvement worth the latency. The original RRF score and rank are preserved in `retrieval_score` and `retrieval_rank`, so experiments can inspect both the first-stage and cross-encoder rankings. The BGE reranker is more expensive on this CPU, so it remains an optional research comparison rather than the default.

### What to learn from this task

1. **Candidate generation:** dense and lexical retrievers try to keep relevant evidence somewhere in the candidate pool. A reranker cannot recover a passage that neither branch retrieved.
2. **Reordering:** the cross-encoder's job is to move the best candidates toward the top, not increase corpus recall by itself.
3. **Latency budget:** every candidate adds a query-passage scoring operation. Candidate pool size and maximum input length are operational parameters.
4. **Evaluation discipline:** a more sophisticated model is not automatically a better system. Keep the base retriever as a baseline and compare using identical questions, labels, and corpus.

## Task 07 — Retrieval latency and performance optimization

### Objective

Reduce warm query latency without silently reducing retrieval quality. The key principle is to measure the stages separately before optimizing them: embedding inference, vector search, lexical search, fusion, and optional reranking.

### First profile: identify the bottleneck

`experiments/retrieval/run_latency_benchmark.py` profiles a warm local CPU request using BGE, in-memory Qdrant, and the same small six-document corpus. Its stage measurements were:

| Stage | Mean latency |
|---|---:|
| BGE query embedding | 14.19 ms |
| Qdrant search | 0.91 ms |
| Dense mapping/overhead | 0.09 ms |
| BM25 retrieval | 0.15 ms |
| RRF/orchestration residual | 0.06 ms |
| Total hybrid retrieval | 15.39 ms |

The main bottleneck is query embedding. Optimizing RRF or adding threads around BM25 would have almost no effect because those stages account for a very small fraction of the request. This is why the default hybrid path remains simple and sequential; parallelism is not added without evidence that it reduces wall-clock latency under realistic load.

### Optimization 1 — BM25 inverted index

The previous BM25 implementation checked every chunk for every query. The optimized `BM25Index` builds a postings list at initialization: each term points to the chunk indexes and term frequencies where it occurs. At query time, the algorithm visits only postings for query terms, accumulates scores for matching chunks, then uses `heapq.nsmallest` to select the top results.

`experiments/retrieval/run_bm25_scaling_benchmark.py` compares this implementation with a full-scan reference. Both are checked to return the same top-five chunk IDs before timing.

| Chunks | Full-scan median | Inverted-index median | Speedup |
|---:|---:|---:|---:|
| 1,000 | 0.738 ms | 0.031 ms | 24.1x |
| 5,000 | 3.593 ms | 0.085 ms | 42.4x |
| 15,000 | 11.634 ms | 0.231 ms | 50.3x |

The inverted index costs a one-time build and extra memory. The current implementation remains in-process and must not be rebuilt for each query. For production multi-worker deployments, use a persistent lexical engine or Qdrant sparse vectors and synchronize document updates/deletions.

### Optimization 2 — bounded query-embedding cache

`backend/retrieval/query_cache.py` adds `CachedQueryEncoder`, an optional LRU wrapper around the existing encoder:

- A new query is embedded normally and its vector is cached.
- A repeated query can reuse the cached vector and skip BGE inference.
- Capacity defaults to a bounded value when constructing the wrapper; the cache evicts the least-recently-used entry when full.
- Cache keys are SHA-256 hashes over the model/query-instruction namespace and query; raw query text is not retained as a cache key.
- It stores vectors in process memory only, never on disk. It caches no documents or retrieval results.
- Qdrant and the server-side document authorization filters are still executed for every request. A cache hit cannot bypass permissions or return stale search results.

In the repeated-query experiment, the cache recorded 72 hits and 9 misses. Mean hybrid latency changed from approximately 15.56 ms uncached to 0.90 ms after warm-up. This is useful when users repeat questions; a unique first-time query still incurs the normal embedding cost. Applications handling sensitive queries should choose cache capacity according to their data-retention policy or leave the cache disabled.

### Optimization 3 — candidate-depth tuning

Hybrid retrieval now requests 10 candidates from each branch by default instead of 20. On the current smoke set:

| Candidate K | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Mean latency |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.222 | 0.444 | 0.556 | 0.319 | 15.23 ms |
| 10 | 0.222 | 0.444 | 0.556 | 0.343 | 15.33 ms |
| 20 | 0.222 | 0.444 | 0.556 | 0.343 | 16.65 ms |

Candidate K=10 retains the same observed ranking metrics as 20 while returning fewer candidates to fusion and reducing payload transfer. The local latency difference is negligible because embedding inference dominates. It is a provisional default only; validate on a larger held-out corpus before treating it as optimal.

### Evaluation additions

The latency benchmark reports Hit@1/3/5, MRR@5, and binary nDCG@5. With one gold evidence span per query, binary nDCG gives full gain to a relevant span and discounts it by its rank. This remains a limited relevance model; a larger evaluation should include multiple graded relevant passages, Recall@K, unanswerable queries, paraphrases, and human judgments.

### Reproduce the experiments

```bash
.venv/bin/python -m experiments.retrieval.run_latency_benchmark
.venv/bin/python -m experiments.retrieval.run_bm25_scaling_benchmark
```

Reports are written to `experiments/retrieval/latency_results.md` and `bm25_scaling_results.md`, with matching JSON files.

### Latency design decision

- Default retrieval path: BGE dense + BM25 inverted index + RRF; no cross-encoder by default.
- Default hybrid candidate depth: 10 per branch, configurable.
- Query embedding cache: optional, bounded, process-local; useful for repeated questions.
- Cross-encoder reranking: optional only. Earlier tests showed material CPU latency and inconsistent quality improvement.
- Do not claim a production latency SLA based on in-memory Qdrant. A deployed benchmark must include remote Qdrant, network, API serialization, concurrent requests, cold starts, and p95/p99 latency.

### What to learn from this task

1. **Profile before optimizing:** optimize the component that consumes the most time, not the component that is easiest to rewrite.
2. **Index once, search many times:** preprocessing and inverted-index construction belong in initialization/indexing, not in each query.
3. **Cache carefully:** cache deterministic, reusable computations such as query embeddings, but do not cache authorization-sensitive retrieval results without a correct tenant/document/version key.
4. **Quality is a guardrail:** candidate depth and caches must be measured alongside Hit@K/MRR/nDCG, not latency alone.
5. **Warm latency is not end-to-end latency:** measure model startup, remote vector search, concurrency, and tail latency separately before production rollout.

## Task 08 — Expanded retrieval evaluation and graded relevance

### Objective

The old retrieval benchmark had nine questions. That was enough to smoke-test integrations, but not enough to compare retrieval strategies reliably. This task creates a versioned evaluation set, adds graded evidence labels and retrieval metrics, includes unanswerable questions, and measures dense/BM25/hybrid on exactly the same corpus and query set.

### Dataset v2

`experiments/retrieval/evaluation_dataset_v2.json` is the versioned source of truth for the experiment. It contains:

- Six fixed source files: the chunker, chunk schema, tokenizer, normalizer, PDF loader, and technical RAG guide.
- 54 manually written questions: 26 answerable and 28 unanswerable.
- Query categories: `exact_identifier`, `paraphrase`, `conceptual`, `multi_evidence`, and `unanswerable`.
- 28 manually labeled evidence spans across the 26 answerable questions, including two multi-evidence questions that require separate source chunks.
- A relevance grade from 1 to 3 for each evidence span. Grade 3 means primary/direct evidence; grade 2 means supporting evidence; grade 1 is available for lower-grade contextual evidence.

Each evidence label stores a source-relative file path, an exact string that must occur in the normalized document, and its grade. The runner converts that exact string into half-open character offsets. This is useful because chunks already preserve offsets into normalized source text. The evaluator fails early if a gold string does not exist, is ambiguous, or is not fully contained by any generated chunk.

For a multi-evidence question, separate gold labels must correspond to distinct retrievable chunks. If two labels can be satisfied by the same chunk, the validator rejects the dataset entry: those statements belong in one passage-level label for ranking purposes. This keeps the ideal ranking used by nDCG well-defined.

### Why more than Hit@K?

Different metrics expose different retrieval failures:

- **Hit@K:** did at least one relevant evidence passage appear in the first K results?
- **Precision@K:** what fraction of the first K returned passages are relevant?
- **Recall@K:** what fraction of all labeled evidence passages were found in the first K?
- **MRR:** how early did the first relevant passage appear? A first result at rank 1 scores 1.0; at rank 2 it scores 0.5.
- **nDCG@K:** were the more important, higher-grade evidence passages ranked near the top? This uses graded gain `2^grade - 1` and discounts lower-ranked results by `log2(rank + 1)`.

Precision and recall measure different things. A system can return a large number of relevant items and achieve high recall while also returning many irrelevant passages and therefore lower precision. MRR only cares about the first relevant result. nDCG considers the order and the relevance grade of multiple results. We report them together rather than optimizing one metric in isolation.

Metrics are macro-averaged across answerable questions. This means each question contributes equally, rather than letting a question with many evidence labels dominate the overall score. Unanswerable questions have no relevance labels and are reported separately.

### Controlled results

Run `.venv/bin/python -m experiments.retrieval.run_retrieval_evaluation`. Dense-only, BM25-only, and Hybrid-RRF use the same six documents, 15 BGE-tokenized chunks, 54 questions, and top-10 result depth. Hybrid uses 10 candidates per branch.

| Method | Hit@5 | Recall@10 | nDCG@10 | MRR@10 | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.885 | 1.000 | 0.775 | 0.712 | 16.20 ms | 17.51 ms |
| BM25 | 0.731 | 0.788 | 0.612 | 0.567 | 0.11 ms | 0.13 ms |
| Hybrid RRF | 0.808 | 0.923 | 0.682 | 0.621 | 16.84 ms | 19.69 ms |

On this evaluation set, dense retrieval has the strongest measured overall coverage and ranking metrics. BM25 is much faster but has lower recall and MRR. Hybrid improves over BM25 on overall Recall@10 and nDCG@10, but it does not beat dense retrieval and has latency similar to or higher than dense. This is an important trade-off: hybrid retrieval is not automatically faster, because it still performs the dense query embedding and Qdrant search, then adds the lexical branch and fusion.

The timings are warm local CPU measurements with in-memory Qdrant. They exclude model load, remote Qdrant network time, API handling, concurrent requests and queueing. They are not production latency guarantees. Small timing differences between dense and hybrid should not be overinterpreted without repeated runs on the deployment environment.

### Unanswerable questions are different

The 28 unanswerable prompts have no gold evidence. Dense and hybrid return ten candidates for every prompt; BM25 returns candidates for all 28 as well (9.89 mean candidates). That is expected: a retrieval system ranks the passages that exist; it does not decide by itself whether those passages are sufficient to answer the user. Counting every returned passage as a false positive would confuse retrieval with abstention.

The next answer-generation stage needs an explicit, calibrated evidence-sufficiency decision. It should learn to say that the answer is not supported when the retrieved context is weak or incomplete. That decision needs its own labeled answerability evaluation before a language model is allowed to answer.

### Implementation and outputs

- `experiments/retrieval/evaluation_metrics.py`: exact evidence-span matching, Hit@K, Precision@K, Recall@K, graded nDCG@K, and MRR.
- `experiments/retrieval/run_retrieval_evaluation.py`: validates the dataset, loads and normalizes source files, creates BGE-tokenized chunks, checks evidence-to-chunk mapping, indexes Qdrant/BM25, and evaluates all methods.
- `tests/unit/retrieval/test_evaluation_metrics.py`: metric correctness, graded ordering, and duplicate-overlap behavior.
- `tests/unit/retrieval/test_evaluation_dataset.py`: dataset counts, source-span resolution, query categories, and multi-evidence label validation.
- `experiments/retrieval/evaluation_v2_results.md` and `evaluation_v2_results.json`: report and per-query raw results.

Run:

```bash
.venv/bin/python -m experiments.retrieval.run_retrieval_evaluation
```

### Limitations and next work

This is a better evaluation protocol, not yet a representative benchmark. The 54 questions are all based on six files from this repository, and there are only 15 chunks at the current chunk configuration. Queries are manually authored by the project team; external technical manuals and independent human relevance judgments are still missing. The unanswerable labels mean facts are absent from the six evaluation files, not that they cannot exist elsewhere. The next evaluation revision should broaden the corpus, add a held-out query set, and include multiple human relevance judgments per question. Only then should we make a final production choice between dense and hybrid retrieval or re-enable a reranker.

### What to learn from this task

1. **Labels define the measurement:** if evidence labels are inaccurate, the metric is inaccurate no matter how sophisticated the formula is.
2. **Recall and precision pull in different directions:** retrieving more candidates can find more relevant passages but can also increase irrelevant results.
3. **MRR and nDCG are ranking metrics:** getting relevant text somewhere in the top 10 is not the same as ranking it first.
4. **Unanswerable is an answerability problem:** retrieval can find nearest passages without proving that an answer exists.
5. **Latency must be paired with relevance:** BM25 is the fastest option here, but dense retrieval found more labeled evidence. The correct system choice depends on the product's latency budget and evidence requirements.

## Task 09 — Evidence sufficiency and abstention gate

### Objective

Retrieval returns the closest indexed passages even when the corpus has no answer. Task 8 exposed this behavior with four negative prompts; this task increases the negative set to 28, examines whether retrieval scores distinguish supported and unsupported questions, and adds a small runtime gate that blocks generation when evidence is absent or its score policy is not calibrated.

### Expand the negative evaluation set

Dataset version `2.1.0` contains 54 questions over the same six source files: 26 answerable questions with 28 exact evidence spans and 28 unanswerable questions. The negative prompts cover missing feature behavior, upload limits, retry configuration, authentication, session policy, deployment settings, encryption, retention, concurrency, rate limits, and observability settings. Every negative query has a reason label and an empty evidence list.

The label has a precise scope: **unanswerable means the requested fact is not supported by these six evaluation files**. It does not mean that the fact cannot exist in some other project document, runtime configuration, or deployment environment. This scope avoids claiming global absence based on one small corpus.

### Score distributions and threshold experiment

`summarize_score_thresholds` takes the top-ranked score per query and summarizes answerable and unanswerable distributions separately for each retrieval method. It reports score type, minimum/median/maximum values, range overlap, and the best threshold measured on the same sample. It also counts queries with no candidates as fail-closed rejections. This is a descriptive experiment, not threshold calibration: choosing and testing the cutoff on the same 54 queries creates optimistic results.

| Method | Score type | Answerable min / median / max | Unanswerable min / median / max | In-sample cutoff | Balanced accuracy | Answerable accepted | Unanswerable rejected |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense | cosine | 0.60165 / 0.76182 / 0.82354 | 0.48521 / 0.61796 / 0.74458 | 0.705474 | 0.887 | 84.6% | 92.9% |
| BM25 | bm25 | 5.86759 / 10.14230 / 22.81931 | 2.53096 / 5.05583 / 9.27729 | 7.480161 | 0.890 | 92.3% | 85.7% |
| Hybrid RRF | rrf | 0.03150 / 0.03252 / 0.03279 | 0.03202 / 0.03252 / 0.03279 | 0.032394 | 0.581 | 76.9% | 39.3% |

All three score ranges overlap. Dense and BM25 show useful same-sample separation, but neither has perfect classification. Hybrid RRF's narrow and overlapping score range performs poorly as a simple threshold signal. This is a useful warning: RRF is designed to fuse rankings, not to create a calibrated confidence score. Raw cosine, BM25, RRF, and cross-encoder scores must not share one threshold.

### Runtime gate

`backend/retrieval/evidence_gate.py` implements `EvidenceSufficiencyGate` with a small constant-time check of the first ranked hit:

1. No candidates → `insufficient`, with generation blocked.
2. Score type has no configured cutoff → `uncalibrated`, with generation blocked.
3. Top score is below the configured cutoff → `insufficient`, with generation blocked.
4. Top score meets its configured cutoff → `sufficient`, allowing the caller to continue to the next evidence validation stage.

The gate stores no query text and makes no extra model or network call, so it does not add meaningful retrieval latency. Thresholds are configured separately by score type. The default mapping is empty on purpose: the current diagnostic cutoffs are not promoted to runtime defaults. A later calibration split and untouched test split must establish operating thresholds under an explicit false-acceptance versus false-rejection cost trade-off.

The gate checks only a top-result score. It does not prove semantic entailment, detect contradictions, or guarantee that a multi-part question has all required evidence. Even after a score passes, the future generation layer must verify that each generated claim is supported by cited passages and must abstain when support is incomplete. This is a lightweight filter, not a substitute for claim verification.

### Implementation and validation

- `backend/retrieval/evidence_gate.py`: immutable decision schema and per-score-type threshold gate.
- `experiments/retrieval/evaluation_metrics.py`: score-distribution and exploratory threshold diagnostics, including no-candidate handling.
- `experiments/retrieval/run_retrieval_evaluation.py`: produces the new score diagnostic table in the Markdown report and stores per-query score details in JSON.
- `tests/unit/retrieval/test_evidence_gate.py`: default abstention, sufficient/insufficient thresholds, empty results, mixed score types, non-finite values, and unsupported configuration.
- `tests/unit/retrieval/test_evaluation_metrics.py`: separable/overlapping distributions, no-candidate rejection, mixed score types, and non-finite scores.
- `tests/unit/retrieval/test_evaluation_dataset.py`: 54-query dataset mix, answerability scope and reason labels, evidence integrity, and multi-evidence separation.

Latest verification: 100 unit tests passed; Ruff passed. The 54-query benchmark ran with BGE on CPU and in-memory Qdrant. These are small local evaluation results, not production calibration or latency guarantees.

### What to learn from this task

1. **Retrieval score is not confidence:** cosine similarity, BM25 relevance, RRF rank fusion, and cross-encoder logits have different meanings and scales.
2. **A nearest neighbor is not an answer:** retrieval always ranks available content unless a separate policy rejects the query.
3. **Calibration needs separate data:** do not select a threshold and report its performance on the same examples as if it generalizes.
4. **False acceptance and false rejection are different costs:** a conservative threshold may block some answerable questions; a permissive threshold may allow unsupported answers. Pick the trade-off using product risk and held-out data.
5. **A score gate is not entailment:** answer generation still needs claim-to-evidence verification, especially for multi-evidence questions.

## Task 10 — Independent technical corpus and held-out abstention evaluation

### Objective

The v2.1 dataset was built only from KnowledgePilot's own implementation files. That was a useful regression set, but it did not test whether retrieval worked on unfamiliar technical documentation. This task adds independent official documentation, pins the exact source revisions, and separates threshold selection from held-out threshold evaluation.

### External source corpus

Four external documents were added under `experiments/retrieval/corpus/external/`:

| Source | Topic | License |
|---|---|---|
| FastAPI dependency tutorial | Dependency injection, `Depends`, reusable `Annotated` dependencies, OpenAPI integration | MIT |
| Sentence Transformers usage guide | Bi-encoder embeddings, cross-encoder reranking, query/document prompts | Apache-2.0 |
| Kubernetes ConfigMaps documentation | Configuration objects, key-value data, size limit, environment variables, immutability | CC BY 4.0 |
| Qdrant project README | Vector types, payload filtering, hybrid search, RRF/DBSF, REST/gRPC | Apache-2.0 |

These files are pinned to the upstream Git commit hashes recorded in `experiments/retrieval/corpus/SOURCES.md`. Their license texts are retained under `experiments/retrieval/corpus/licenses/`. The source files themselves retain their upstream text and format; the evaluation applies KnowledgePilot's existing text normalization and BGE-token-aware chunker in memory.

The external questions cover documented behavior and deliberately request operational facts that the selected pages do not specify. An unanswerable label means only that the answer is unsupported by this declared 10-document evaluation corpus; it does not imply that the fact cannot be present in some other version or deployment document.

### Dataset v3 and split policy

`experiments/retrieval/evaluation_dataset_v3.json` contains 86 queries over 10 source documents and produces 51 BGE-tokenized chunks with the current 400/60 chunk configuration:

| Split | Questions | Answerable | Unanswerable | Purpose |
|---|---:|---:|---:|---|
| Development | 54 | 26 | 28 | Original repository-derived regression set; not used for threshold selection |
| Calibration | 16 | 8 | 8 | Select one cutoff per score type |
| Test | 16 | 8 | 8 | Apply the selected cutoff unchanged |

There are 44 exact evidence spans across 42 answerable queries. Every evidence string must be present in the normalized source and fully contained in a generated chunk. Dataset tests also verify unique question IDs, source metadata, the split sizes, and disjoint calibration/test question IDs.

Threshold evaluation uses **two-fold grouped source-document holdout**. Fold A calibrates on FastAPI/Sentence Transformers and tests on Kubernetes/Qdrant; Fold B reverses those groups. Each side gets a separate index containing the six shared repository development documents plus only its two assigned external documents. Each external source is tested once out of fold. The base `split` column in the dataset and worksheet records Fold A; `fold_b_split` records the reverse assignment.

### Provisional qrels and human review

The 32 external prompts and their provisional labels are also exported to `experiments/retrieval/corpus/HUMAN_QREL_REVIEW.csv`. Those initial judgments are model-authored from the source files; they are not independent human relevance judgments. A reviewer should check whether each question is answerable from its cited source, whether the selected evidence really supports it, and whether its grade is appropriate. The blank reviewer fields are intentionally left unfilled. Do not describe these qrels as human-reviewed until a reviewer has completed that worksheet.

### Calibration and held-out results

Run the v3 experiment with:

```bash
.venv/bin/python -m experiments.retrieval.run_retrieval_evaluation \
  --dataset experiments/retrieval/evaluation_dataset_v3.json \
  --report experiments/retrieval/evaluation_v3_results.md \
  --json experiments/retrieval/evaluation_v3_results.json
```

The retrieval relevance metrics below are macro-averaged over all 42 answerable queries, including development, calibration, and test prompts. They compare methods on the mixed full corpus. The valid grouped threshold-transfer results are reported in Task 11, where calibration and test use physically separate indexes.

| Method | Hit@5 | Recall@10 | nDCG@10 | MRR@10 | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.929 | 0.976 | 0.762 | 0.698 | 47.68 ms | 83.02 ms |
| BM25 | 0.857 | 0.869 | 0.745 | 0.712 | 0.30 ms | 0.48 ms |
| Hybrid RRF | 0.905 | 0.952 | 0.770 | 0.719 | 44.34 ms | 69.81 ms |

The earlier one-direction cutoff table has been superseded. Task 11 corrects the evaluator so calibration and test use separate source-specific indexes, then reverses the source groups in a second fold. Use the Task 11 fold-level and out-of-fold results below; do not copy the earlier single-split thresholds into configuration.

The runtime `EvidenceSufficiencyGate` remains unconfigured by default. Human-reviewed qrels, more source documents, and a larger untouched test set are still required before choosing a production cutoff.

### Implementation and validation

- `experiments/retrieval/corpus/external/`: four pinned official upstream source documents.
- `experiments/retrieval/corpus/licenses/`: the corresponding MIT, Apache-2.0, and CC BY 4.0 license texts.
- `experiments/retrieval/corpus/SOURCES.md`: source URLs, commit hashes, attribution, and corpus/split notes.
- `experiments/retrieval/corpus/HUMAN_QREL_REVIEW.csv`: blank human-review fields for the 32 external queries.
- `experiments/retrieval/corpus/PROVISIONAL_QREL_AUDIT.md`: model-only check of the 32 external labels; not a substitute for human review.
- `experiments/retrieval/evaluation_dataset_v3.json`: 86-query dataset with development/calibration/test split labels and exact gold evidence spans.
- `experiments/retrieval/evaluation_metrics.py`: `evaluate_threshold_policy` applies a pre-selected cutoff without re-optimizing on held-out rows; empty retrieval results fail closed.
- `experiments/retrieval/run_retrieval_evaluation.py`: accepts `--dataset`, `--report`, and `--json` arguments; it selects cutoffs on calibration prompts and reports held-out test performance separately.
- `experiments/retrieval/evaluation_v3_results.md` and `evaluation_v3_results.json`: summary report and per-query scores.

### What to learn from this task

1. **External documents matter:** a system can perform well on code written by its own developers and still struggle with unfamiliar manuals or API documentation.
2. **Calibration and test are different jobs:** choose the threshold on calibration data, freeze it, and measure on test data exactly once.
3. **Document holdout requires index isolation:** test queries must not retrieve from calibration-only source documents; Task 11 builds separate indexes to enforce this.
4. **Human labels are separate from model labels:** an exact text match proves the span exists; it does not prove the span is the best evidence or that the question's answerability label is correct.
5. **False acceptance and false abstention must both be measured:** blocking unsupported answers is not useful if the system also blocks too many answerable requests.

## Task 11 — Two-fold document holdout and provisional qrel audit

### Objective and leakage correction

A query-level holdout is not sufficient when calibration and test use the same source manuals: a threshold can learn the score distribution of a source and then be evaluated on different questions from that same source. The first in-progress document-split implementation also had a code-path issue: it assigned questions by source but still ran both groups against one combined retrieval index. That was not a true document-held-out test.

The evaluator now builds **separate calibration and test indexes for every fold**. Each index contains the six repository-derived development documents as shared background plus only the two external documents assigned to that side. The opposite fold's external documents are excluded from that index.

### Two-fold source grouping

| Fold | Calibration documents | Held-out test documents |
|---|---|---|
| Fold A | FastAPI dependencies; Sentence Transformers usage | Kubernetes ConfigMaps; Qdrant README |
| Fold B | Kubernetes ConfigMaps; Qdrant README | FastAPI dependencies; Sentence Transformers usage |

Each fold has 16 calibration and 16 test prompts (eight answerable and eight unsupported on each side). The source sets are disjoint within each fold. Reversing the groups means every one of the four external documents is tested once, with a threshold selected from the other two. The out-of-fold summary therefore aggregates 32 predictions: 16 answerable and 16 unsupported.

The retriever is still evaluated once on the complete ten-document corpus for overall relevance and latency metrics. Those all-corpus quality metrics must not be confused with the separate fold-index threshold experiment.

### Provisional qrel audit

The 32 external prompts were checked against their declared source pages. There are 16 positive prompts with one exact grade-3 evidence span each and 16 negative prompts scoped to a specific source page. The evidence resolver confirms that all 16 positive spans occur uniquely in normalized source text and fit inside generated chunks. `experiments/retrieval/corpus/PROVISIONAL_QREL_AUDIT.md` records the model-only source consistency pass.

This is **not human review**. Exact substring matching and one model's audit do not establish that the qrel is the best passage, that the answerability judgment is correct, or that independent reviewers would agree. All 32 rows in `HUMAN_QREL_REVIEW.csv` remain `pending`. The worksheet includes both `split` (Fold A) and `fold_b_split` assignments so a reviewer can see the two source groupings.

### Overall retrieval quality and latency

These metrics are computed over all 42 answerable questions on the full ten-document index. They are not the grouped out-of-fold answerability scores.

| Method | Hit@5 | Recall@10 | nDCG@10 | MRR@10 | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.929 | 0.976 | 0.762 | 0.698 | 47.68 ms | 83.02 ms |
| BM25 | 0.857 | 0.869 | 0.745 | 0.712 | 0.30 ms | 0.48 ms |
| Hybrid RRF | 0.905 | 0.952 | 0.770 | 0.719 | 44.34 ms | 69.81 ms |

On this local warm-CPU benchmark, BM25 is much faster than dense/hybrid retrieval but has somewhat lower Recall@10. Hybrid improves MRR/nDCG relative to the prior run but remains expensive because it includes dense retrieval. These results are specific to 10 documents and a small CPU evaluation; they are not production latency guarantees.

### Fold-level threshold transfer

Each method uses its own score type and a separate cutoff. The cutoff is chosen on that fold's calibration index and applied unchanged to its held-out index.

| Method | Fold | Cutoff | Calibration balanced accuracy | Test balanced accuracy | Answerable accepted | Unsupported rejected |
|---|---|---:|---:|---:|---:|---:|
| Dense / cosine | A | 0.752454 | 0.875 | 0.688 | 75.0% | 62.5% |
| Dense / cosine | B | 0.790372 | 0.875 | 0.688 | 50.0% | 87.5% |
| BM25 | A | 11.623273 | 0.875 | 0.875 | 87.5% | 87.5% |
| BM25 | B | 11.320133 | 0.875 | 0.750 | 87.5% | 62.5% |
| Hybrid / RRF | A | 0.032394 | 0.625 | 0.750 | 100.0% | 50.0% |
| Hybrid / RRF | B | 0.032390 | 0.750 | 0.625 | 75.0% | 50.0% |

### Out-of-fold answerability results

| Method | Answerable accepted | Unsupported rejected | False abstention | False acceptance | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Dense / cosine | 62.5% (10/16) | 75.0% (12/16) | 37.5% | 25.0% | 0.688 |
| BM25 | 87.5% (14/16) | 75.0% (12/16) | 12.5% | 25.0% | 0.812 |
| Hybrid / RRF | 87.5% (14/16) | 50.0% (8/16) | 12.5% | 50.0% | 0.688 |

BM25 has the strongest measured balance on this provisional set. But it still accepts four of 16 unsupported prompts. Hybrid accepts a similar share of answerable prompts but also passes half of the unsupported questions. Dense rejects more unsupported prompts than hybrid but falsely abstains on six of 16 answerable prompts. No method establishes a reliable operating point.

A single threshold cannot be inferred from the aggregate table: each fold used its own calibration threshold. The results show cross-source score transfer, not a final calibrated production policy. With only two source documents per side and eight examples per class per fold, the estimates are noisy. One changed answer changes a fold's class-specific rate by 12.5 percentage points.

### Implementation and validation

- `evaluation_dataset_v3.json`: two grouped source folds; external questions carry a `scope_source`.
- `run_retrieval_evaluation.py`: validates source assignments, builds isolated per-fold indexes, calibrates only on the calibration side, and applies the cutoff unchanged to the held-out side.
- `HUMAN_QREL_REVIEW.csv`: 32 prompts, Fold A and Fold B assignments, reviewer fields blank, statuses pending.
- `PROVISIONAL_QREL_AUDIT.md`: model-only label/evidence audit, explicitly not human review.
- `evaluation_v3_results.md` and `.json`: complete retrieval comparison, fold-level thresholds, and out-of-fold answerability metrics.

The runtime `EvidenceSufficiencyGate` remains unconfigured by default. Do not move any of these provisional thresholds into runtime configuration. Next, an independent reviewer should validate the qrels, then the corpus should be expanded to substantially more manuals and source families before recalibrating.

### What to learn from this task

1. **Split the source, not only the prompt:** different questions from the same manual can still share source-specific score characteristics.
2. **An actual holdout needs an isolated index:** labeling a question as test while retrieving from a corpus containing calibration documents is not source-level isolation.
3. **Grouped cross-validation reduces dependence on one arbitrary split:** each source is held out once, but four documents are still far too few to claim broad generalization.
4. **Report error types separately:** BM25's 87.5% acceptance of answerable prompts is useful only when considered alongside its 25% false-acceptance rate.
5. **Automated qrel checks are not human annotation:** exact evidence presence is necessary, but independent reviewers must still validate support and answerability.


## Task 12 — Expanded official technical corpus and v4 grouped holdout

### Objective

The v3 set had only four external technical sources. This task expands it to eight external source documents, adds more answerability questions, and tests whether a threshold learned from one set of source families transfers to a different set. The goal is broader evaluation—not to declare the gate production-ready.

### Four additional official documents

| New source | Main technical topics | Pinned source / license |
|---|---|---|
| Docker Compose startup order | Dependency ordering, service readiness, healthchecks, restart behavior | `docker/docs` pinned commit; Apache-2.0 |
| OpenTelemetry signals | Traces, metrics, logs, baggage, proposal-stage signals | `open-telemetry/opentelemetry.io` pinned commit; CC BY 4.0 |
| Prometheus data model | Time series, metric names, labels, samples, timestamps | `prometheus/docs` pinned commit; Apache-2.0 |
| PostgreSQL 18.7 indexes | Index trade-offs, B-tree behavior, index maintenance and planner use | `postgres/postgres` release `REL_18_7`; PostgreSQL License |

The exact 40-character Git revisions, source URLs, retained license texts, and attribution are in `experiments/retrieval/corpus/SOURCES.md`. The original upstream source files remain unmodified. PostgreSQL's file is DocBook SGML, not Markdown. For retrieval, the benchmark loader extracts `title`, `para`, `programlisting`, and `synopsis` blocks using BeautifulSoup's XML parser, removes inline DocBook markup, and normalizes whitespace. It keeps the original SGML file and source path for provenance; it does not index the raw tags as ordinary prose.

### Dataset v4 composition

`experiments/retrieval/evaluation_dataset_v4.json` contains:

| Component | Documents | Questions | Answerable | Unsupported |
|---|---:|---:|---:|---:|
| Repository-derived development | 6 | 54 | 26 | 28 |
| External technical sources | 8 | 64 | 32 | 32 |
| **Total** | **14** | **118** | **58** | **60** |

The BGE 400/60 tokenizer configuration generated 97 chunks. The 60 positive evidence spans are exact strings in normalized source content and are checked for unique occurrence and chunk containment before retrieval evaluation. Each external source has four positive and four corpus-scoped unsupported questions. “Unsupported” means the requested information is not supported by this declared corpus; it does not mean that the information cannot exist in another page, version, or deployment guide.

### Two-fold grouped source holdout

| Fold | Calibration documents | Held-out test documents |
|---|---|---|
| Fold A | FastAPI; Sentence Transformers; Docker Compose; OpenTelemetry | Kubernetes; Qdrant; Prometheus; PostgreSQL |
| Fold B | Kubernetes; Qdrant; Prometheus; PostgreSQL | FastAPI; Sentence Transformers; Docker Compose; OpenTelemetry |

Every fold builds separate calibration and test indexes. Each index includes the six shared repository-derived documents plus only that side's four external documents; the opposite external group is excluded. Each fold has 32 calibration and 32 test prompts, with 16 answerable and 16 unsupported prompts in each split. Reversing the source groups means every external source is held out once.

This design fixes a key evaluation mistake: changing a query's split label is not enough. The held-out queries must retrieve against an index that does not contain the calibration-only external documents. The evaluator now enforces that isolation and validates fold metadata before it runs.

### Retrieval quality and latency

All-corpus relevance metrics are macro-averaged over the 58 answerable queries. Latency is measured after warm-up on a local CPU with in-memory Qdrant.

| Method | Hit@5 | Recall@10 | nDCG@10 | MRR@10 | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.948 | 0.966 | 0.799 | 0.748 | 26.23 ms | 30.06 ms |
| BM25 | 0.879 | 0.888 | 0.796 | 0.772 | 0.35 ms | 0.51 ms |
| Hybrid RRF | 0.897 | 0.966 | 0.811 | 0.769 | 27.08 ms | 30.81 ms |

BM25 is still about two orders of magnitude faster in this small local benchmark. Dense and hybrid have higher Recall@10 (0.966 versus 0.888), meaning they find a larger share of labeled evidence in their top ten. Hybrid has the highest nDCG@10, while BM25 has the highest MRR@10. These differences should be interpreted on this 14-document sample only. The measurements omit model startup, network/remote Qdrant, API serialization, concurrency and queueing; they are not service-level objectives.

### Out-of-fold answerability / abstention results

Each fold's threshold is selected only from that fold's calibration indexes and is applied unchanged to its held-out indexes. The table aggregates the 64 external predictions, with each external source held out once.

| Method | Answerable accepted | Unsupported rejected | False abstention | False acceptance | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Dense / cosine | 65.6% (21/32) | 78.1% (25/32) | 34.4% | 21.9% | 0.719 |
| BM25 | 71.9% (23/32) | 84.4% (27/32) | 28.1% | 15.6% | 0.781 |
| Hybrid / RRF | 93.8% (30/32) | 40.6% (13/32) | 6.2% | 59.4% | 0.672 |

BM25 has the best combined balance on this version and is much faster, but it still incorrectly accepts 5 of 32 unsupported prompts and falsely abstains on 9 of 32 answerable prompts. Dense rejects more unsupported prompts than hybrid, but falsely abstains on 11 answerable prompts. Hybrid is permissive: it accepts 30/32 answerable prompts, but also passes 19/32 unsupported prompts. It therefore cannot be selected by looking only at answerable acceptance or retrieval recall.

The two folds use separate thresholds. The out-of-fold aggregate is therefore not a single calibrated cutoff. There are only four external documents per side and 16 prompts per class in each fold. These sample sizes remain too small for stable production error estimates. Do not move any reported threshold into runtime configuration.

### Human qrel review status

`experiments/retrieval/corpus/HUMAN_QREL_REVIEW.csv` now contains 64 external questions, each with Fold A and Fold B assignments. All 64 `review_status` cells remain `pending`; reviewer answerability, grade, evidence/reason, and notes are blank. `PROVISIONAL_QREL_AUDIT.md` contains a model-only source consistency audit. It is not independent human annotation, reviewer agreement, or evidence that the qrels are authoritative.

An independent reviewer must verify whether each question is answerable from the scoped source, whether the selected evidence is sufficient and correctly graded, and whether an unsupported prompt is really unsupported in the page version being evaluated. Update reviewer fields rather than overwriting model labels without traceability.

### Implementation and validation

- `experiments/retrieval/evaluation_dataset_v4.json`: 14 documents, 118 questions, 8 external sources, 2 grouped source folds.
- `experiments/retrieval/run_retrieval_evaluation.py`: supports dataset v4 and DocBook SGML text extraction; builds isolated calibration/test indexes for each fold.
- `experiments/retrieval/corpus/external/`: four added official technical documents (the original four retained).
- `experiments/retrieval/corpus/licenses/`: corresponding license texts.
- `experiments/retrieval/corpus/SOURCES.md`: immutable source revisions, attribution, license, and text transformation descriptions.
- `experiments/retrieval/corpus/HUMAN_QREL_REVIEW.csv`: 64 pending reviewer rows; no fields marked reviewed.
- `experiments/retrieval/corpus/PROVISIONAL_QREL_AUDIT.md`: model-only consistency audit; not a human review substitute.
- `experiments/retrieval/evaluation_v4_results.md` and `.json`: retrieval metrics, fold-specific thresholds, and out-of-fold answerability results.

The runtime `EvidenceSufficiencyGate` remains unconfigured. The next meaningful step is independent review of the 64 provisional qrels and, ideally, adding more manuals from additional source families before selecting a production policy. A retrieval score passing the fast threshold gate would still not prove that the passage entails every part of a generated answer.

### What to learn from this task

1. **Wider source coverage reveals distribution shift:** the threshold and score behavior can change across documentation families and writing styles.
2. **Retrieval quality and abstention quality are different metrics:** high Recall@10 does not automatically mean unsupported prompts are safely rejected.
3. **The fastest method may be a useful first-stage filter:** BM25 is very cheap locally, but it still makes false accepts and false abstentions.
4. **Hybrid retrieval has a permissiveness trade-off:** it recovered most answerable prompts but allowed many unsupported prompts through its current score policy.
5. **A model audit is not human annotation:** exact substring and source-scope checks reduce mechanical qrel errors, but human relevance review is still required.

## Task 13 — AI source-grounded qrel audit (completed with methodology deviation)

At the user's request, an AI-only source audit was performed instead of waiting for two human reviewers. The audit covers all 64 external questions, agrees with all 64 provisional labels, and validates all 32 supported evidence quotations as exact spans in their pinned local sources. The item-level record is in experiments/retrieval/corpus/AI_QREL_REVIEW.csv; the report is AI_QREL_REVIEW.md. This is a completed AI audit, not completed human annotation or inter-annotator agreement.

### Methodological boundary: AI review is not human annotation

Dataset v4 has 64 provisional external questions. Exact evidence-span matching proves that a quotation exists in the normalized source text; it does not prove the question is correctly classified, that the selected passage completely answers it, or that independent reviewers agree. An AI re-check is still an automated/model judgment, not an independent human annotation. The runtime evidence gate must remain unconfigured until the human review and subsequent evaluation are complete.

### Blinded reviewer worksheets

Two separate worksheets have been prepared:

- `experiments/retrieval/corpus/HUMAN_QREL_REVIEWER_1.csv`
- `experiments/retrieval/corpus/HUMAN_QREL_REVIEWER_2.csv`

Each contains all 64 questions, the pinned upstream source URL and commit, the source file path, and the review fields. Neither file reveals the model's provisional answerability or evidence, reducing the risk that reviewers simply agree with the model. Both contain 64 `pending` rows and blank reviewer fields at creation.

`HUMAN_QREL_REVIEW.csv` is retained as the earlier unblinded audit ledger. It is not the primary independent review form. `HUMAN_QREL_REVIEW_GUIDE.md` defines the rubric, evidence quotation format, and adjudication procedure.

### Review rubric

| Reviewer answerability | Meaning | Allowed grade |
|---|---|---:|
| `supported` | The pinned source completely answers the question | 2 or 3 |
| `partial` | The source supports only part of the question or leaves a material ambiguity | 1 or 2 |
| `unsupported` | The pinned page/chapter does not provide evidence for the answer | 0 |

Grade 3 means direct and complete evidence; grade 2 means clear support through synthesis; grade 1 means weak or partial evidence; grade 0 means no support. Supported/partial rows must include exact source quotation(s), separated with `---` if there are multiple passages. Unsupported rows must include a concise reason. A reviewer may use `needs_adjudication` when the question/source scope is ambiguous.

### Validation and disagreement detection

`experiments/retrieval/validate_human_qrels.py` validates that:

- Both reviewers supplied exactly the 64 expected IDs without duplicates or omissions.
- Pinned URL, commit, source path, query text, query type, and fold metadata were not changed.
- Answerability, grade, and status values follow the review schema.
- Supported/partial quotations exist in the corresponding normalized source text.
- Answerability and grade disagreements between reviewers are reported for adjudication.

Run the review validator after both reviewers return their files:

```bash
.venv/bin/python -m experiments.retrieval.validate_human_qrels
.venv/bin/python -m experiments.retrieval.validate_human_qrels --require-complete
```

The first command reports progress and issues. The second exits non-zero while there are pending rows, unresolved adjudication flags, invalid records, or disagreements. Exact text validation is a mechanical check; it does not decide whether the human interpretation is correct.

### Current status and dependency

**AI audit status: Complete — 64/64 rows checked, 0 provisional-label disagreements, 0 validator issues.**

**Human review status: Not performed — both blinded worksheets remain untouched, with 64 pending rows each.**

| Worksheet | Reviewed | Pending | Adjudication flags |
|---|---:|---:|---:|
| Reviewer 1 | 0 | 64 | 0 |
| Reviewer 2 | 0 | 64 | 0 |

No human labels have been fabricated or inferred. The AI audit did not promote the provisional labels to human-validated ground truth or change the canonical dataset. If the project deliverable requires human annotation, two people must still independently complete the worksheets, disagreements must be adjudicated, and grouped evaluation must be re-run. The evidence gate remains unconfigured.

### What to learn from this task

1. **Blind review reduces anchoring:** reviewers should not see the model's provisional evidence or answerability before making their own judgment.
2. **Agreement is measurable:** two independent reviews make disagreements visible instead of hiding them in a single annotation.
3. **Evidence needs source verification:** a quotation must come from the exact pinned page and support the whole answer, not merely share keywords.
4. **Automation validates structure, not truth:** the validator can check exact spans and consistency rules but cannot replace a human reading the source.

### Module 01 completion count

Tasks 01–12 and the AI-only Task 13 alternative are recorded complete. The original independent human-review method remains unperformed and is a separate follow-up only if human-annotated qrels are required. The module notes do not declare a fixed total task count or formal exit checklist, so no larger remaining-task total can be stated.
