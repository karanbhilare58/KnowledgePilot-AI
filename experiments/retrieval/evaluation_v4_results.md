# Retrieval evaluation — dataset 4.0.0

## Dataset and configuration

- Dataset version: `4.0.0`
- Source documents: 14
- Chunks: 97
- Total questions: 118
- Answerable / unanswerable: 58 / 60
- Gold evidence spans: 60
- Embedding model/device: `BAAI/bge-small-en-v1.5` / `cpu`
- Chunk size / overlap: 400 / 60 model-token spans
- Final top-K: 10; hybrid candidate-K: 10
- Warm-up / measured repetitions: 1 / 3
- Relevance metrics are macro-averaged over answerable queries only.

## Retrieval quality and latency

| Method | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Recall@10 | Precision@5 | nDCG@5 | nDCG@10 | MRR@10 | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.603 | 0.862 | 0.948 | 0.940 | 0.966 | 0.193 | 0.781 | 0.790 | 0.737 | 35.05 | 51.07 |
| bm25 | 0.690 | 0.845 | 0.879 | 0.862 | 0.888 | 0.176 | 0.786 | 0.796 | 0.772 | 0.36 | 0.60 |
| hybrid_rrf | 0.655 | 0.862 | 0.879 | 0.862 | 0.966 | 0.176 | 0.773 | 0.810 | 0.767 | 31.69 | 47.89 |

## Evaluation splits

| Split | Total | Answerable | Unanswerable |
|---|---:|---:|---:|
| development | 54 | 26 | 28 |
| calibration | 32 | 16 | 16 |
| test | 32 | 16 | 16 |

## Query-type breakdown

### dense

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 1.000 | 0.718 | 0.628 |
| exact_identifier | 10 | 1.000 | 0.850 | 0.800 |
| external_conceptual | 19 | 1.000 | 0.857 | 0.809 |
| external_paraphrase | 10 | 1.000 | 0.869 | 0.825 |
| multi_evidence | 2 | 1.000 | 0.731 | 0.750 |
| paraphrase | 6 | 0.667 | 0.503 | 0.450 |

### bm25

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 0.818 | 0.718 | 0.682 |
| exact_identifier | 10 | 0.800 | 0.638 | 0.588 |
| external_conceptual | 19 | 0.947 | 0.921 | 0.912 |
| external_paraphrase | 10 | 1.000 | 0.913 | 0.883 |
| multi_evidence | 2 | 0.750 | 0.319 | 0.375 |
| paraphrase | 6 | 0.833 | 0.772 | 0.750 |

### hybrid_rrf

| Query type | Count | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|
| conceptual | 11 | 0.909 | 0.701 | 0.633 |
| exact_identifier | 10 | 1.000 | 0.767 | 0.697 |
| external_conceptual | 19 | 1.000 | 0.924 | 0.901 |
| external_paraphrase | 10 | 1.000 | 0.876 | 0.833 |
| multi_evidence | 2 | 1.000 | 0.477 | 0.500 |
| paraphrase | 6 | 0.833 | 0.722 | 0.690 |

## Unanswerable-query diagnostic

| Method | Unanswerable queries | Queries returning candidates | Mean candidates returned |
|---|---:|---:|---:|
| dense | 60 | 60 | 10.00 |
| bm25 | 60 | 60 | 10.00 |
| hybrid_rrf | 60 | 60 | 10.00 |

Returned candidates are not automatically evidence that an answer exists. A retriever ranks the closest available passages even for questions the corpus cannot answer.

## Two-fold source-document holdout and answerability test

Each fold builds independent calibration and test indexes. Each index contains the six shared repository development documents plus only the external documents assigned to that side of the fold. Calibration-only external documents are never in the test index, and test-only external documents are never in the calibration index. The cutoff is fitted on the calibration-side queries and applied unchanged to the test-side queries. The two folds reverse the source groups, so every external query is evaluated exactly once out of fold. Cosine, BM25, and RRF use separate method-specific cutoffs.

### Fold-level transfer results

| Method | Fold | Calibration sources | Held-out sources | Cutoff | Calibration balanced accuracy | Test balanced accuracy | Answerable accepted | Unanswerable rejected |
|---|---|---|---|---:|---:|---:|---:|---:|
| dense | fold_a | docker_compose_startup_order, fastapi_dependencies, opentelemetry_signals, sentence_transformers_usage | kubernetes_configmap, postgresql_indexes, prometheus_data_model, qdrant_readme | 0.752866 | 0.844 | 0.688 | 75.0% | 62.5% |
| dense | fold_b | kubernetes_configmap, postgresql_indexes, prometheus_data_model, qdrant_readme | docker_compose_startup_order, fastapi_dependencies, opentelemetry_signals, sentence_transformers_usage | 0.792484 | 0.781 | 0.750 | 56.2% | 93.8% |
| bm25 | fold_a | docker_compose_startup_order, fastapi_dependencies, opentelemetry_signals, sentence_transformers_usage | kubernetes_configmap, postgresql_indexes, prometheus_data_model, qdrant_readme | 15.636995 | 0.844 | 0.719 | 62.5% | 81.2% |
| bm25 | fold_b | kubernetes_configmap, postgresql_indexes, prometheus_data_model, qdrant_readme | docker_compose_startup_order, fastapi_dependencies, opentelemetry_signals, sentence_transformers_usage | 16.129120 | 0.781 | 0.844 | 81.2% | 87.5% |
| hybrid_rrf | fold_a | docker_compose_startup_order, fastapi_dependencies, opentelemetry_signals, sentence_transformers_usage | kubernetes_configmap, postgresql_indexes, prometheus_data_model, qdrant_readme | 0.032394 | 0.656 | 0.719 | 87.5% | 56.2% |
| hybrid_rrf | fold_b | kubernetes_configmap, postgresql_indexes, prometheus_data_model, qdrant_readme | docker_compose_startup_order, fastapi_dependencies, opentelemetry_signals, sentence_transformers_usage | 0.032262 | 0.719 | 0.625 | 100.0% | 25.0% |

### Out-of-fold results (all 64 external queries)

| Method | Answerable accepted | Unanswerable rejected | False abstention | False acceptance | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| dense (64 queries; 32 positive / 32 negative) | 65.6% | 78.1% | 34.4% | 21.9% | 0.719 |
| bm25 (64 queries; 32 positive / 32 negative) | 71.9% | 84.4% | 28.1% | 15.6% | 0.781 |
| hybrid_rrf (64 queries; 32 positive / 32 negative) | 93.8% | 40.6% | 6.2% | 59.4% | 0.672 |

### Source-cluster uncertainty (exploratory)

The query-level rates above treat all queries as separate Bernoulli trials. Because questions are grouped within source documents, the following complementary intervals resample whole source documents and macro-average per-source error rates. Only eight external source documents are available, so these intervals are unstable and do not replace a larger independent holdout.

| Method | Sources | Macro false acceptance | Source-cluster bootstrap 95% CI | Macro false abstention | Source-cluster bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| dense | 8 | 21.9% | 6.2%–40.6% | 34.4% | 21.9%–43.8% |
| bm25 | 8 | 15.6% | 3.1%–31.2% | 28.1% | 18.8%–37.5% |
| hybrid_rrf | 8 | 59.4% | 37.5%–78.1% | 6.2% | 0.0%–15.6% |

#### Per-source error rates

| Method | Held-out source | Unanswerable accepted | False acceptance | Answerable rejected | False abstention |
|---|---|---:|---:|---:|---:|
| dense | docker_compose_startup_order | 0/4 | 0.0% | 1/4 | 25.0% |
| dense | fastapi_dependencies | 0/4 | 0.0% | 2/4 | 50.0% |
| dense | kubernetes_configmap | 2/4 | 50.0% | 1/4 | 25.0% |
| dense | opentelemetry_signals | 0/4 | 0.0% | 2/4 | 50.0% |
| dense | postgresql_indexes | 3/4 | 75.0% | 0/4 | 0.0% |
| dense | prometheus_data_model | 0/4 | 0.0% | 2/4 | 50.0% |
| dense | qdrant_readme | 1/4 | 25.0% | 1/4 | 25.0% |
| dense | sentence_transformers_usage | 1/4 | 25.0% | 2/4 | 50.0% |
| bm25 | docker_compose_startup_order | 2/4 | 50.0% | 0/4 | 0.0% |
| bm25 | fastapi_dependencies | 0/4 | 0.0% | 1/4 | 25.0% |
| bm25 | kubernetes_configmap | 0/4 | 0.0% | 2/4 | 50.0% |
| bm25 | opentelemetry_signals | 0/4 | 0.0% | 1/4 | 25.0% |
| bm25 | postgresql_indexes | 2/4 | 50.0% | 2/4 | 50.0% |
| bm25 | prometheus_data_model | 1/4 | 25.0% | 1/4 | 25.0% |
| bm25 | qdrant_readme | 0/4 | 0.0% | 1/4 | 25.0% |
| bm25 | sentence_transformers_usage | 0/4 | 0.0% | 1/4 | 25.0% |
| hybrid_rrf | docker_compose_startup_order | 4/4 | 100.0% | 0/4 | 0.0% |
| hybrid_rrf | fastapi_dependencies | 3/4 | 75.0% | 0/4 | 0.0% |
| hybrid_rrf | kubernetes_configmap | 1/4 | 25.0% | 1/4 | 25.0% |
| hybrid_rrf | opentelemetry_signals | 3/4 | 75.0% | 0/4 | 0.0% |
| hybrid_rrf | postgresql_indexes | 0/4 | 0.0% | 0/4 | 0.0% |
| hybrid_rrf | prometheus_data_model | 3/4 | 75.0% | 1/4 | 25.0% |
| hybrid_rrf | qdrant_readme | 3/4 | 75.0% | 0/4 | 0.0% |
| hybrid_rrf | sentence_transformers_usage | 2/4 | 50.0% | 0/4 | 0.0% |

The out-of-fold table aggregates each source's predictions from the fold in which that source was held out. Different folds use different calibration cutoffs, so this is a grouped cross-validation diagnostic, not one universal cutoff. All labels remain model-authored provisional qrels and require independent human review.

The runtime EvidenceSufficiencyGate still has no default threshold. Configure a per-score-type cutoff only after human review and a substantially larger representative test. A score passing the gate is not proof that a passage entails an answer.

## Interpretation limits

The evaluation uses 14 documents and 118 manually authored questions, with 58 answerable and 60 unanswerable labels. Unanswerable means not supported by the declared source corpus, not that the fact cannot exist elsewhere.
The original repository-only questions are retained as development data and excluded from threshold calibration and held-out testing. External qrels are model-authored provisional labels, not independent human judgments.

Latency is measured after model warm-up on a local CPU with in-memory Qdrant. It excludes model startup, remote database network latency, API serialization, concurrency, and queueing. These numbers must not be presented as a production SLO.
