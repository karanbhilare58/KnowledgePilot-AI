# Embedding experiment 01 — BGE + Qdrant dense retrieval

## Configuration

- Model: `BAAI/bge-small-en-v1.5`
- Embedding dimension: 384
- Model maximum sequence length: 512 tokens
- Query instruction: `Represent this sentence for searching relevant passages: `
- Chunk size / overlap: 400 / 60 model-token spans
- Qdrant mode: server (http://127.0.0.1:6333)
- Indexed chunks: 15
- Actual model-token count per chunk: mean 321.5, max 402

## Retrieval results

| Queries | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---:|---:|---:|---:|---:|
| 9 | 0.111 | 0.222 | 0.556 | 0.233 |

## Query-level evidence retrieval

- **Which limits are used by default for each text chunk?** — not in top 5
- **Can these word-like tokens be treated as the model tokenizer output?** — rank 1
- **What transformations preserve source code formatting during cleanup?** — rank 5
- **How does extraction tie text to a specific PDF page?** — rank 2
- **How does the sliding window begin after its overlap?** — rank 5
- **What parent attributes travel with each generated segment?** — not in top 5
- **How does segmentation keep original punctuation and spaces?** — not in top 5
- **What boundary coordinates are exposed by a segment?** — rank 5
- **Why should an index retain where each extracted passage originated?** — not in top 5

## Interpretation limits

This is a small, manually labeled smoke benchmark on a fixed six-document corpus. It validates the model-tokenizer → chunker → embedding → Qdrant → search path. It is not a representative production retrieval benchmark, and the result should not be compared directly with the earlier BM25 run as though the corpora and ranking mechanisms were identical. Evaluate on real technical manuals and a larger held-out query set before tuning chunk size, query instructions, or relevance thresholds.
