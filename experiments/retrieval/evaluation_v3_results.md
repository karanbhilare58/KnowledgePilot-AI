# Retrieval evaluation — dataset 3.0.0

## Dataset and configuration

- Dataset version: `3.0.0`
- Source documents: 10
- Chunks: 51
- Total questions: 86
- Answerable / unanswerable: 42 / 44
- Gold evidence spans: 44
- Embedding model/device: `BAAI/bge-small-en-v1.5` / `cpu`
- Chunk size / overlap: 400 / 60 model-token spans
- Final top-K: 10; hybrid candidate-K: 10
- Warm-up / measured repetitions: 1 / 3
- Relevance metrics are macro-averaged over answerable queries only.

## Retrieval quality and latency

| Method | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Recall@10 | Precision@5 | nDCG@5 | nDCG@10 | MRR@10 | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.548 | 0.833 | 0.929 | 0.917 | 0.976 | 0.190 | 0.741 | 0.762 | 0.698 | 16.44 | 18.04 |
| bm25 | 0.595 | 0.833 | 0.857 | 0.833 | 0.869 | 0.171 | 0.730 | 0.745 | 0.712 | 0.15 | 0.19 |
| hybrid_rrf | 0.548 | 0.857 | 0.881 | 0.857 | 0.952 | 0.176 | 0.724 | 0.761 | 0.707 | 16.55 | 17.53 |

## Evaluation splits

| Split | Total | Answerable | Unanswerable |
|---|---:|---:|---:|
| development | 54 | 26 | 28 |
| calibration | 16 | 8 | 8 |
| test | 16 | 8 | 8 |

## Query-type breakdown

### dense

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 1.000 | 0.719 | 0.630 |
| exact_identifier | 10 | 1.000 | 0.900 | 0.867 |
| external_conceptual | 8 | 1.000 | 0.829 | 0.771 |
| external_paraphrase | 5 | 1.000 | 0.739 | 0.650 |
| multi_evidence | 2 | 1.000 | 0.731 | 0.750 |
| paraphrase | 6 | 0.833 | 0.551 | 0.467 |

### bm25

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 0.818 | 0.718 | 0.682 |
| exact_identifier | 10 | 0.800 | 0.649 | 0.600 |
| external_conceptual | 8 | 1.000 | 0.954 | 0.938 |
| external_paraphrase | 5 | 1.000 | 0.800 | 0.733 |
| multi_evidence | 2 | 0.750 | 0.319 | 0.375 |
| paraphrase | 6 | 0.833 | 0.772 | 0.750 |

### hybrid_rrf

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 0.909 | 0.701 | 0.633 |
| exact_identifier | 10 | 1.000 | 0.782 | 0.714 |
| external_conceptual | 8 | 1.000 | 0.908 | 0.875 |
| external_paraphrase | 5 | 1.000 | 0.752 | 0.667 |
| multi_evidence | 2 | 1.000 | 0.484 | 0.500 |
| paraphrase | 6 | 0.833 | 0.738 | 0.708 |

## Unanswerable-query diagnostic

| Method | Unanswerable queries | Queries returning candidates | Mean candidates returned |
|---|---:|---:|---:|
| dense | 44 | 44 | 10.00 |
| bm25 | 44 | 44 | 10.00 |
| hybrid_rrf | 44 | 44 | 10.00 |

Returned candidates are not automatically evidence that an answer exists. A retriever ranks the closest available passages even for questions the corpus cannot answer.

## Calibrated cutoffs and held-out answerability test

For each method, the top-score cutoff was selected using only the calibration queries. That fixed cutoff was then applied unchanged to the separate test queries. No threshold was re-optimized on the test split. Cosine, BM25, and RRF scores use separate cutoffs because their scales are not comparable.

| Method | Score type | Calibration cutoff | Calibration balanced accuracy | Test balanced accuracy | Test answerable accepted | Test unanswerable rejected | Test false acceptance |
|---|---|---:|---:|---:|---:|---:|---:|
| dense | cosine | 0.800920 | 0.812 | 0.750 | 50.0% | 100.0% | 0.0% |
| bm25 | bm25 | 17.010754 | 0.812 | 0.750 | 50.0% | 100.0% | 0.0% |
| hybrid_rrf | rrf | 0.032270 | 0.688 | 0.688 | 75.0% | 62.5% | 37.5% |

The calibration and test prompts are disjoint, but both splits query the same combined corpus. This is query-level holdout, not document-level holdout. The labels are model-authored provisional qrels and still require independent human review. Treat the result as an initial external-source check, not production calibration.

The runtime EvidenceSufficiencyGate still has no default threshold. Configure a per-score-type cutoff only after human review and a substantially larger representative test. A score passing the gate is not proof that a passage entails an answer.

## Interpretation limits

The evaluation uses 10 documents and 86 manually authored questions, with 42 answerable and 44 unanswerable labels. Unanswerable means not supported by the declared source corpus, not that the fact cannot exist elsewhere.
The original repository-only questions are retained as development data and excluded from threshold calibration and held-out testing. External qrels are model-authored provisional labels, not independent human judgments.

Latency is measured after model warm-up on a local CPU with in-memory Qdrant. It excludes model startup, remote database network latency, API serialization, concurrency, and queueing. These numbers must not be presented as a production SLO.
