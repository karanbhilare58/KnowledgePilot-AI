# Retrieval evaluation 02 — Expanded technical query set

## Dataset and configuration

- Dataset version: `2.1.0`
- Source documents: 6
- Chunks: 15
- Total questions: 54
- Answerable / unanswerable: 26 / 28
- Gold evidence spans: 28
- Embedding model/device: `BAAI/bge-small-en-v1.5` / `cpu`
- Chunk size / overlap: 400 / 60 model-token spans
- Final top-K: 10; hybrid candidate-K: 10
- Warm-up / measured repetitions: 1 / 3
- Relevance metrics are macro-averaged over answerable queries only.

## Retrieval quality and latency

| Method | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Recall@10 | Precision@5 | nDCG@5 | nDCG@10 | MRR@10 | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.577 | 0.808 | 0.885 | 0.865 | 1.000 | 0.185 | 0.728 | 0.775 | 0.712 | 16.20 | 17.51 |
| bm25 | 0.423 | 0.692 | 0.731 | 0.712 | 0.788 | 0.146 | 0.583 | 0.612 | 0.567 | 0.11 | 0.13 |
| hybrid_rrf | 0.462 | 0.808 | 0.808 | 0.769 | 0.923 | 0.162 | 0.628 | 0.682 | 0.621 | 16.84 | 19.69 |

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
| conceptual | 11 | 0.909 | 0.654 | 0.571 |
| exact_identifier | 7 | 1.000 | 0.725 | 0.648 |
| multi_evidence | 2 | 1.000 | 0.477 | 0.500 |
| paraphrase | 6 | 0.833 | 0.750 | 0.722 |

## Unanswerable-query diagnostic

| Method | Unanswerable queries | Queries returning candidates | Mean candidates returned |
|---|---:|---:|---:|
| dense | 28 | 28 | 10.00 |
| bm25 | 28 | 28 | 9.89 |
| hybrid_rrf | 28 | 28 | 10.00 |

Returned candidates are not automatically evidence that an answer exists. A retriever ranks the closest available passages even for questions the corpus cannot answer.

## Top-score threshold diagnostic — exploratory only

A minimum top-score cutoff is an inexpensive first-stage signal. The score scales are method-specific, and the best threshold below is selected and measured on the same sample; it is not a validated production operating point.

| Method | Score type | Answerable min / median / max | Unanswerable min / median / max | Ranges overlap? | Best in-sample cutoff | Balanced accuracy | Answerable accepted | Unanswerable rejected |
|---|---|---:|---:|:---:|---:|---:|---:|---:|
| dense | cosine | 0.60165 / 0.76182 / 0.82354 | 0.48521 / 0.61796 / 0.74458 | yes | 0.705474 | 0.887 | 84.6% | 92.9% |
| bm25 | bm25 | 5.86759 / 10.14230 / 22.81931 | 2.53096 / 5.05583 / 9.27729 | yes | 7.480161 | 0.890 | 92.3% | 85.7% |
| hybrid_rrf | rrf | 0.03150 / 0.03252 / 0.03279 | 0.03202 / 0.03252 / 0.03279 | yes | 0.032394 | 0.581 | 76.9% | 39.3% |

The runtime EvidenceSufficiencyGate therefore has no default thresholds and abstains with uncalibrated status. Configure independent cutoffs by score type only after selecting them on a calibration split and checking them on a separate held-out set. A score threshold is a fast filter, not proof that a passage entails the requested answer.

## Interpretation limits

The questions and evidence spans are manually authored from this repository's six-source development corpus. The evaluation checks exact identifiers, paraphrases, conceptual questions, multi-evidence retrieval, and 28 unanswerable prompts. Metrics are macro averages over 26 answerable queries; unanswerable prompts are evaluated separately. Negative prompts ask for configuration, deployment, security, capacity, and policy facts absent from these six source files. They do not prove that such facts are absent from every possible project or deployment document.

Latency is measured after model warm-up on a local CPU with in-memory Qdrant. It excludes model startup, remote database network latency, API serialization, concurrency, and queueing. These numbers must not be presented as a production SLO.
