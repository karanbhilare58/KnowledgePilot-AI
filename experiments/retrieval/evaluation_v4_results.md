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

Across all three methods, 31/31 false acceptances had a top-ranked passage from the query's own source document. These are topical-but-non-answering matches, not primarily cross-source retrieval errors. A source-match rule alone would not solve the evidence-sufficiency problem; a separate answerability or claim-to-passage entailment check is needed.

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

#### Held-out false-acceptance case review

These are unanswerable held-out queries that crossed the threshold calibrated on the opposite source group. They are listed for error analysis only; do not use this test-fold drilldown to retune the threshold.

##### dense — 7 false acceptances

| Query ID | Query | Query source | Top retrieved source | Top score | Calibrated cutoff |
|---|---|---|---|---:|---:|
| Q067 | What embedding dimension is mandatory for every Sentence Transformer model? | sentence_transformers_usage | sentence_transformers_usage | 0.795610 | 0.792484 |
| Q075 | What key-rotation interval does the ConfigMap documentation prescribe for Kubernetes encryption keys? | kubernetes_configmap | kubernetes_configmap | 0.787526 | 0.752866 |
| Q078 | How many etcd replicas store each ConfigMap in a Kubernetes cluster by default? | kubernetes_configmap | kubernetes_configmap | 0.771543 | 0.752866 |
| Q085 | What p99 search-latency guarantee does the Qdrant README provide for one million vectors? | qdrant_readme | qdrant_readme | 0.768305 | 0.752866 |
| Q115 | What is the maximum number of indexes that PostgreSQL permits on a single table? | postgresql_indexes | postgresql_indexes | 0.791750 | 0.752866 |
| Q117 | Does PostgreSQL automatically create an index on every foreign-key referencing column, and which one by default? | postgresql_indexes | postgresql_indexes | 0.804032 | 0.752866 |
| Q118 | At what exact percentage of table rows does PostgreSQL switch from a sequential scan to an index scan? | postgresql_indexes | postgresql_indexes | 0.785891 | 0.752866 |

##### bm25 — 5 false acceptances

| Query ID | Query | Query source | Top retrieved source | Top score | Calibrated cutoff |
|---|---|---|---|---:|---:|
| Q091 | What is the default global timeout in seconds that Compose waits for every dependency to become ready? | docker_compose_startup_order | docker_compose_startup_order | 23.414602 | 16.129120 |
| Q094 | Which default healthcheck interval is applied to all services when a Compose file omits interval? | docker_compose_startup_order | docker_compose_startup_order | 21.016622 | 16.129120 |
| Q107 | What is the maximum number of labels allowed on a Prometheus time series? | prometheus_data_model | prometheus_data_model | 22.890121 | 15.636995 |
| Q117 | Does PostgreSQL automatically create an index on every foreign-key referencing column, and which one by default? | postgresql_indexes | postgresql_indexes | 15.790884 | 15.636995 |
| Q118 | At what exact percentage of table rows does PostgreSQL switch from a sequential scan to an index scan? | postgresql_indexes | postgresql_indexes | 15.797062 | 15.636995 |

##### hybrid_rrf — 19 false acceptances

| Query ID | Query | Query source | Top retrieved source | Top score | Calibrated cutoff |
|---|---|---|---|---:|---:|
| Q059 | What database connection-pool size does the dependency tutorial configure? | fastapi_dependencies | fastapi_dependencies | 0.032522 | 0.032262 |
| Q060 | What timeout in seconds does FastAPI enforce before cancelling a slow dependency function? | fastapi_dependencies | fastapi_dependencies | 0.032522 | 0.032262 |
| Q061 | How many automatic retries does the tutorial configure when a dependency encounters a database error? | fastapi_dependencies | fastapi_dependencies | 0.032787 | 0.032262 |
| Q067 | What embedding dimension is mandatory for every Sentence Transformer model? | sentence_transformers_usage | sentence_transformers_usage | 0.032787 | 0.032262 |
| Q070 | Which exact GPU model is required to run the Sentence Transformers usage examples? | sentence_transformers_usage | sentence_transformers_usage | 0.032266 | 0.032262 |
| Q078 | How many etcd replicas store each ConfigMap in a Kubernetes cluster by default? | kubernetes_configmap | kubernetes_configmap | 0.032522 | 0.032394 |
| Q083 | What is the default maximum vector dimensionality allowed by a Qdrant collection? | qdrant_readme | qdrant_readme | 0.032787 | 0.032394 |
| Q084 | How many replicas does Qdrant create by default for every newly created collection? | qdrant_readme | qdrant_readme | 0.032522 | 0.032394 |
| Q085 | What p99 search-latency guarantee does the Qdrant README provide for one million vectors? | qdrant_readme | qdrant_readme | 0.032522 | 0.032394 |
| Q091 | What is the default global timeout in seconds that Compose waits for every dependency to become ready? | docker_compose_startup_order | docker_compose_startup_order | 0.032266 | 0.032262 |
| Q092 | What is the maximum number of dependencies a Compose service may declare? | docker_compose_startup_order | docker_compose_startup_order | 0.032522 | 0.032262 |
| Q093 | How many retries does Compose apply by default when a dependency uses service_started? | docker_compose_startup_order | docker_compose_startup_order | 0.032266 | 0.032262 |
| Q094 | Which default healthcheck interval is applied to all services when a Compose file omits interval? | docker_compose_startup_order | docker_compose_startup_order | 0.032787 | 0.032262 |
| Q099 | What is the default trace sampling probability configured by OpenTelemetry? | opentelemetry_signals | opentelemetry_signals | 0.032787 | 0.032262 |
| Q100 | What is the default retention duration for OpenTelemetry metrics? | opentelemetry_signals | opentelemetry_signals | 0.032787 | 0.032262 |
| Q101 | What is the maximum baggage payload size in bytes defined by this signals overview? | opentelemetry_signals | opentelemetry_signals | 0.032787 | 0.032262 |
| Q107 | What is the maximum number of labels allowed on a Prometheus time series? | prometheus_data_model | prometheus_data_model | 0.032787 | 0.032394 |
| Q108 | What scrape interval does Prometheus use by default according to this data-model page? | prometheus_data_model | prometheus_data_model | 0.032787 | 0.032394 |
| Q109 | How many days of metric history does this page say Prometheus retains by default? | prometheus_data_model | prometheus_data_model | 0.032787 | 0.032394 |


The out-of-fold table aggregates each source's predictions from the fold in which that source was held out. Different folds use different calibration cutoffs, so this is a grouped cross-validation diagnostic, not one universal cutoff. All labels remain model-authored provisional qrels and require independent human review.

The runtime EvidenceSufficiencyGate still has no default threshold. Configure a per-score-type cutoff only after human review and a substantially larger representative test. A score passing the gate is not proof that a passage entails an answer.

## Interpretation limits

The evaluation uses 14 documents and 118 manually authored questions, with 58 answerable and 60 unanswerable labels. Unanswerable means not supported by the declared source corpus, not that the fact cannot exist elsewhere.
The original repository-only questions are retained as development data and excluded from threshold calibration and held-out testing. External qrels are model-authored provisional labels, not independent human judgments.

Latency is measured after model warm-up on a local CPU with in-memory Qdrant. It excludes model startup, remote database network latency, API serialization, concurrency, and queueing. These numbers must not be presented as a production SLO.
