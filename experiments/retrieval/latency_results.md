# Retrieval experiment 04 — Latency profiling and candidate tuning

## Environment and method

- Embedding model: `BAAI/bge-small-en-v1.5`
- Device: `cpu`
- Documents / chunks: 6 / 15
- Queries: 9
- Warm-up rounds per query: 2
- Measured rounds per query: 8
- Qdrant mode: in-memory local client
- Latency excludes model startup and document indexing; it measures warm query execution.

## Candidate depth: quality and speed

| Candidate K per branch | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Binary nDCG@5 | Mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.222 | 0.444 | 0.556 | 0.319 | 0.376 | 15.23 | 15.03 | 16.32 |
| 10 | 0.222 | 0.444 | 0.556 | 0.343 | 0.396 | 15.33 | 15.21 | 16.32 |
| 20 | 0.222 | 0.444 | 0.556 | 0.343 | 0.396 | 16.65 | 15.45 | 27.18 |

## Stage profile (candidate_k=10, uncached query embeddings)

| Stage | Mean ms | p95 ms |
|---|---:|---:|
| Query embedding | 14.19 | 15.09 |
| Qdrant search | 0.91 | 0.96 |
| Dense mapping/overhead | 0.09 | 0.10 |
| BM25 retrieval | 0.15 | 0.17 |
| RRF/orchestration residual | 0.06 | 0.07 |
| Total hybrid retrieval | 15.39 | 16.29 |

The RRF/orchestration residual is computed as total hybrid time minus measured dense and BM25 component time. It includes request-copying, fusion, response assembly, and timer noise; it is not a pure RRF kernel measurement.

## Repeated-query embedding cache

- Cache capacity: 256 unique query embeddings
- Cache hits / misses: 72 / 9
- Mean uncached hybrid latency: 15.56 ms
- Mean cached hybrid latency: 0.90 ms

The cache is process-local, bounded LRU, and stores SHA-256 keys plus embedding vectors (not raw query strings). It caches query embeddings only. Qdrant still applies authorization filters and retrieves current documents on every request. It helps repeated questions; it does not speed up unique queries after the cache is cold.

## Interpretation and limitations

Use the smallest candidate depth that preserves the required retrieval quality on a representative held-out set. A smaller candidate pool reduces vector-store payload transfer and fusion work, but may remove relevant evidence before fusion. Do not select the setting using this nine-query smoke set alone.

The in-memory Qdrant results do not include network latency to a separate Qdrant server. This is a warm, single-process CPU diagnostic with a very small corpus; it is not a production p95 or concurrency benchmark. Measure the deployed API, Qdrant network, and concurrent load separately before claiming an SLA.
