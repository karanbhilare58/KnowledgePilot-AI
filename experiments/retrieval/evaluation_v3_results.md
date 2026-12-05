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
| dense | 0.548 | 0.833 | 0.929 | 0.917 | 0.976 | 0.190 | 0.741 | 0.762 | 0.698 | 47.68 | 83.02 |
| bm25 | 0.595 | 0.833 | 0.857 | 0.833 | 0.869 | 0.171 | 0.730 | 0.745 | 0.712 | 0.30 | 0.48 |
| hybrid_rrf | 0.571 | 0.857 | 0.905 | 0.881 | 0.952 | 0.181 | 0.742 | 0.770 | 0.719 | 44.34 | 69.81 |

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
| conceptual | 11 | 0.909 | 0.734 | 0.678 |
| exact_identifier | 10 | 1.000 | 0.785 | 0.718 |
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

## Two-fold source-document holdout and answerability test

Each fold builds independent calibration and test indexes. Each index contains the six shared repository development documents plus only the external documents assigned to that side of the fold. Calibration-only external documents are never in the test index, and test-only external documents are never in the calibration index. The cutoff is fitted on the calibration-side queries and applied unchanged to the test-side queries. The two folds reverse the source groups, so every external query is evaluated exactly once out of fold. Cosine, BM25, and RRF use separate method-specific cutoffs.

### Fold-level transfer results

| Method | Fold | Calibration sources | Held-out sources | Cutoff | Calibration balanced accuracy | Test balanced accuracy | Answerable accepted | Unanswerable rejected |
|---|---|---|---|---:|---:|---:|---:|---:|
| dense | fold_a | fastapi_dependencies, sentence_transformers_usage | kubernetes_configmap, qdrant_readme | 0.752454 | 0.875 | 0.688 | 75.0% | 62.5% |
| dense | fold_b | kubernetes_configmap, qdrant_readme | fastapi_dependencies, sentence_transformers_usage | 0.790372 | 0.875 | 0.688 | 50.0% | 87.5% |
| bm25 | fold_a | fastapi_dependencies, sentence_transformers_usage | kubernetes_configmap, qdrant_readme | 11.623273 | 0.875 | 0.875 | 87.5% | 87.5% |
| bm25 | fold_b | kubernetes_configmap, qdrant_readme | fastapi_dependencies, sentence_transformers_usage | 11.320133 | 0.875 | 0.750 | 87.5% | 62.5% |
| hybrid_rrf | fold_a | fastapi_dependencies, sentence_transformers_usage | kubernetes_configmap, qdrant_readme | 0.032394 | 0.625 | 0.750 | 100.0% | 50.0% |
| hybrid_rrf | fold_b | kubernetes_configmap, qdrant_readme | fastapi_dependencies, sentence_transformers_usage | 0.032390 | 0.750 | 0.625 | 75.0% | 50.0% |

### Out-of-fold results (all 32 external queries)

| Method | Answerable accepted | Unanswerable rejected | False abstention | False acceptance | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| dense (32 queries; 16 positive / 16 negative) | 62.5% | 75.0% | 37.5% | 25.0% | 0.688 |
| bm25 (32 queries; 16 positive / 16 negative) | 87.5% | 75.0% | 12.5% | 25.0% | 0.812 |
| hybrid_rrf (32 queries; 16 positive / 16 negative) | 87.5% | 50.0% | 12.5% | 50.0% | 0.688 |

The out-of-fold table aggregates each source's predictions from the fold in which that source was held out. Different folds use different calibration cutoffs, so this is a grouped cross-validation diagnostic, not one universal cutoff. All labels remain model-authored provisional qrels and require independent human review.

The runtime EvidenceSufficiencyGate still has no default threshold. Configure a per-score-type cutoff only after human review and a substantially larger representative test. A score passing the gate is not proof that a passage entails an answer.

## Interpretation limits

The evaluation uses 10 documents and 86 manually authored questions, with 42 answerable and 44 unanswerable labels. Unanswerable means not supported by the declared source corpus, not that the fact cannot exist elsewhere.
The original repository-only questions are retained as development data and excluded from threshold calibration and held-out testing. External qrels are model-authored provisional labels, not independent human judgments.

Latency is measured after model warm-up on a local CPU with in-memory Qdrant. It excludes model startup, remote database network latency, API serialization, concurrency, and queueing. These numbers must not be presented as a production SLO.
