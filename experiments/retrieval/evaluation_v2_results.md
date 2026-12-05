# Retrieval evaluation 02 — Expanded technical query set

## Dataset and configuration

- Dataset version: `2.0.0`
- Source documents: 6
- Chunks: 15
- Total questions: 30
- Answerable / unanswerable: 26 / 4
- Gold evidence spans: 28
- Embedding model/device: `BAAI/bge-small-en-v1.5` / `cpu`
- Chunk size / overlap: 400 / 60 model-token spans
- Final top-K: 10; hybrid candidate-K: 10
- Warm-up / measured repetitions: 1 / 3
- Relevance metrics are macro-averaged over answerable queries only.

## Retrieval quality and latency

| Method | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Recall@10 | Precision@5 | nDCG@5 | nDCG@10 | MRR@10 | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.577 | 0.808 | 0.885 | 0.865 | 1.000 | 0.185 | 0.728 | 0.775 | 0.712 | 30.31 | 34.57 |
| bm25 | 0.423 | 0.692 | 0.731 | 0.712 | 0.788 | 0.146 | 0.583 | 0.612 | 0.567 | 0.19 | 0.30 |
| hybrid_rrf | 0.462 | 0.808 | 0.808 | 0.769 | 0.962 | 0.162 | 0.628 | 0.693 | 0.625 | 32.16 | 39.37 |

## Query-type breakdown

### dense

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 1.000 | 0.719 | 0.630 |
| exact_identifier | 7 | 1.000 | 0.929 | 0.905 |
| multi_evidence | 2 | 1.000 | 0.731 | 0.750 |
| paraphrase | 6 | 1.000 | 0.711 | 0.626 |

### bm25

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 0.818 | 0.654 | 0.598 |
| exact_identifier | 7 | 0.714 | 0.498 | 0.429 |
| multi_evidence | 2 | 0.750 | 0.307 | 0.333 |
| paraphrase | 6 | 0.833 | 0.772 | 0.750 |

### hybrid_rrf

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 0.909 | 0.688 | 0.616 |
| exact_identifier | 7 | 1.000 | 0.673 | 0.576 |
| multi_evidence | 2 | 1.000 | 0.477 | 0.500 |
| paraphrase | 6 | 1.000 | 0.798 | 0.739 |

## Unanswerable-query diagnostic

| Method | Unanswerable queries | Queries returning candidates | Mean candidates returned |
|---|---:|---:|---:|
| dense | 4 | 4 | 10.00 |
| bm25 | 4 | 4 | 10.00 |
| hybrid_rrf | 4 | 4 | 10.00 |

This diagnostic does not label returned candidates as false answers. A retriever always ranks the closest available passages; deciding that the evidence is insufficient requires a calibrated abstention or answerability stage, which is not part of this retrieval-only benchmark.

## Interpretation limits

The questions and evidence spans are manually authored from this repository's six-source development corpus. The evaluation now checks exact identifiers, paraphrases, conceptual questions, multi-evidence retrieval, and unanswerable prompts, but it is still not a representative customer corpus. Metrics are macro averages over 26 answerable queries; the four unanswerable prompts are reported separately.

Latency is measured after model warm-up on a local CPU with in-memory Qdrant. It excludes model startup, remote database network latency, API serialization, concurrency, and queueing. These numbers must not be presented as a production SLO.
