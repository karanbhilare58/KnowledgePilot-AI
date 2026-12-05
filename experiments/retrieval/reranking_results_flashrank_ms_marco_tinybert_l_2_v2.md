# Retrieval experiment 03 — Hybrid RRF vs. cross-encoder reranking

## Configuration

- Embedding model: `BAAI/bge-small-en-v1.5`
- Reranker backend: `flashrank`
- Reranker: `ms-marco-TinyBERT-L-2-v2`
- Source documents: 6
- Indexed chunks: 15
- Labeled queries: 9
- Hybrid candidate pool: up to 20 candidates
- Final top-k: 5
- Reranker max input length: 512 tokens

## Before vs. after reranking

| Metric | Hybrid RRF | Hybrid + reranker |
|---|---:|---:|
| Hit@1 | 0.222 | 0.111 |
| Hit@3 | 0.444 | 0.444 |
| Hit@5 | 0.556 | 0.444 |
| MRR@5 | 0.343 | 0.241 |
| Mean latency (ms) | 16.71 | 81.96 |
| p95 latency (ms) | 18.68 | 83.60 |

## What the reranker changes

Hybrid RRF selects candidates using independent dense and lexical rankings. The cross-encoder then evaluates each query together with each candidate passage and reorders only that candidate pool. The output score is the reranker's relevance score, not a probability. `retrieval_score` preserves the original RRF score for debugging and comparison.

The benchmark's strict success rule requires a returned chunk to fully contain the manually labeled evidence span. With only six source documents and nine queries, one question changes Hit@K by 0.111. A positive or negative metric movement is therefore only a smoke-test signal, not a reliable production conclusion.

Latency includes hybrid retrieval and cross-encoder inference on the local CPU. Results are from one run and are not capacity guarantees. A larger candidate pool, longer passages, and a larger reranker increase inference cost.

## Per-query evidence ranks

### Which limits are used by default for each text chunk?
- Hybrid RRF: not in top 5
- After reranking: not in top 5

### Can these word-like tokens be treated as the model tokenizer output?
- Hybrid RRF: rank 1
- After reranking: rank 1

### What transformations preserve source code formatting during cleanup?
- Hybrid RRF: rank 4
- After reranking: rank 2

### How does extraction tie text to a specific PDF page?
- Hybrid RRF: rank 1
- After reranking: rank 3

### How does the sliding window begin after its overlap?
- Hybrid RRF: not in top 5
- After reranking: not in top 5

### What parent attributes travel with each generated segment?
- Hybrid RRF: not in top 5
- After reranking: not in top 5

### How does segmentation keep original punctuation and spaces?
- Hybrid RRF: not in top 5
- After reranking: not in top 5

### What boundary coordinates are exposed by a segment?
- Hybrid RRF: rank 3
- After reranking: not in top 5

### Why should an index retain where each extracted passage originated?
- Hybrid RRF: rank 2
- After reranking: rank 3
