# Retrieval experiment 02 — Dense vs. BM25 vs. Hybrid RRF

## Shared configuration

- Embedding model: `BAAI/bge-small-en-v1.5`
- Embedding dimension: 384
- Chunk size / overlap: 400 / 60 BGE token spans
- Source documents: 6
- Indexed chunks: 15
- Labeled queries: 9
- Final top-k: 5
- Hybrid candidate-k per branch: 20
- RRF rank constant: 60
- All methods use the same normalized source text, BGE-tokenized chunks, and evidence labels.

## Head-to-head results

| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Mean latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| dense | 0.111 | 0.222 | 0.556 | 0.233 | 23.72 | 24.56 |
| bm25 | 0.333 | 0.444 | 0.556 | 0.417 | 0.17 | 0.27 |
| hybrid_rrf | 0.222 | 0.444 | 0.556 | 0.343 | 23.70 | 25.71 |

## Interpretation

BM25 and dense retrieval use different relevance signals. BM25 rewards lexical overlap and is useful for exact terms, identifiers, and error strings. Dense retrieval uses BGE semantic similarity and can retrieve paraphrases with different wording. Reciprocal Rank Fusion combines their ranked lists using rank positions rather than comparing incomparable raw scores.

The latency values include local query processing and, for dense retrieval, CPU embedding inference. They are measured on one local run and are not capacity or production latency guarantees. The p95 estimate is especially unstable with only nine questions.

This corpus contains only six documents and nine manually labeled questions. The strict metric requires a retrieved chunk to fully contain its gold evidence span. Treat the results as a controlled integration comparison, not a production quality claim. Expand the corpus and labels before tuning the ranking configuration.

## Per-query evidence ranks

### Which limits are used by default for each text chunk?
- dense: not in top 5
- bm25: not in top 5
- hybrid_rrf: not in top 5

### Can these word-like tokens be treated as the model tokenizer output?
- dense: rank 1
- bm25: rank 1
- hybrid_rrf: rank 1

### What transformations preserve source code formatting during cleanup?
- dense: rank 5
- bm25: rank 4
- hybrid_rrf: rank 4

### How does extraction tie text to a specific PDF page?
- dense: rank 2
- bm25: rank 1
- hybrid_rrf: rank 1

### How does the sliding window begin after its overlap?
- dense: rank 5
- bm25: not in top 5
- hybrid_rrf: not in top 5

### What parent attributes travel with each generated segment?
- dense: not in top 5
- bm25: not in top 5
- hybrid_rrf: not in top 5

### How does segmentation keep original punctuation and spaces?
- dense: not in top 5
- bm25: not in top 5
- hybrid_rrf: not in top 5

### What boundary coordinates are exposed by a segment?
- dense: rank 5
- bm25: rank 2
- hybrid_rrf: rank 3

### Why should an index retain where each extracted passage originated?
- dense: not in top 5
- bm25: rank 1
- hybrid_rrf: rank 2
