# Retrieval experiment 05 — BM25 inverted-index scaling

- Query: `JWT refresh access token`
- Top-K: 5
- Warmups: 3; measured calls: 30
- The full-scan reference precomputes term frequencies exactly once, as the earlier BM25 implementation did.
- Both methods are checked to return identical top-K chunk IDs before timing.

| Chunks | Index build ms | Full scan mean ms | Inverted mean ms | Full scan median ms | Inverted median ms | Median speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 31.76 | 0.749 | 0.031 | 0.738 | 0.031 | 24.1x |
| 5,000 | 235.03 | 3.639 | 0.085 | 3.593 | 0.085 | 42.4x |
| 15,000 | 508.12 | 11.675 | 0.232 | 11.634 | 0.231 | 50.3x |

## Interpretation

The full-scan method examines every chunk for each query. The inverted-index method visits only postings for the query terms, then selects top-K without sorting every matching document. The index has a one-time build cost and uses additional memory for its postings lists. Query results must remain identical; speed is not useful if ranking changes unexpectedly.

These are synthetic, single-process measurements. Real corpora have different term distributions, document lengths, filters, and concurrency. Use them to validate the algorithmic change, not to predict deployed latency.
