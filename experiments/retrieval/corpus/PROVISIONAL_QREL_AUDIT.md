# Provisional external qrel audit — dataset v4

Audit date: 2026-12-06
Auditor: model-only source consistency review
Status: provisional; AI source-grounded follow-up audit complete; human annotation is not required for the agreed project scope

Follow-up: a second, item-level AI source-grounded audit is recorded in
AI_QREL_REVIEW.md and AI_QREL_REVIEW.csv. It agrees with all 64 provisional
labels and validates all 32 positive quotes against normalized source text.
This remains AI-only review, not independent human annotation.

## Scope and limits

This audit checks that each positive label points to a direct passage in its declared upstream source and that each unsupported prompt asks for a value, limit, default, or guarantee not stated on its scoped page. It is a model-only consistency pass, not an independent annotator, does not establish inter-annotator agreement, and must not be described as human review.

## Summary

| Source document | Positive labels | Unsupported labels | Positive evidence check | Unsupported scope check |
|---|---:|---:|---|---|
| FastAPI dependencies | 4 | 4 | Dependency declaration, execution, reusable aliases, OpenAPI integration | Pool size, timeout, retries, call-count limits are not specified on this tutorial page |
| Sentence Transformers usage | 4 | 4 | Input modalities, two-stage retrieval, query/document encoders, example encoding | No universal dimension, token limit, similarity threshold, or required GPU is specified |
| Kubernetes ConfigMaps | 4 | 4 | Purpose, size limit, data/binaryData, envFrom behavior | No key rotation, TTL, admission key-count, or etcd replica policy is specified |
| Qdrant README | 4 | 4 | Points/payload, vector types, payload operators, fusion strategies | No default max dimension, replication factor, p99 guarantee, or at-rest encryption algorithm is specified |
| Docker Compose startup order | 4 | 4 | Dependency ordering, running-versus-ready distinction, service_healthy, dependent restart behavior | No global readiness timeout, dependency-count maximum, service_started retries, or default healthcheck interval is specified on this page |
| OpenTelemetry signals | 4 | 4 | Signal purpose, supported signal set, signal definition, proposal-stage categories | No default sampling rate, metrics retention, baggage size limit, or exporter port is specified on this page |
| Prometheus data model | 4 | 4 | Time-series definition, labels as identity, label changes create new series, sample structure | No maximum label count, default scrape interval, retention duration, or query sample limit is specified on this page |
| PostgreSQL indexes | 4 | 4 | Index performance trade-off, automatic index maintenance/planner use, UPDATE/DELETE/join use, B-tree equality/range behavior | No maximum index count, default B-tree fillfactor, automatic foreign-key index policy, or fixed scan selectivity threshold is specified in this chapter |
| **Total** | **32** | **32** | **32/32 evidence spans resolve uniquely** | **32 source-scoped unsupported prompts audited** |

The v4 evidence resolver confirms that every positive span occurs exactly once in normalized source text. The benchmark's chunk-separation validator further checks that every positive span is fully contained in an indexed chunk. These are necessary mechanical checks, not independent judgments about passage completeness or answerability.

## Item-level map

| Query IDs | Provisional judgment | Source-specific focus |
|---|---|---|
| Q055–Q058 | Supported | FastAPI dependency declaration, request-time execution, alias reuse, OpenAPI integration |
| Q059–Q062 | Unsupported on scoped page | FastAPI pool size, dependency timeout, retry policy, dependency call limit |
| Q063–Q066 | Supported | Sentence Transformers modalities, bi-/cross-encoder, encode_query, encode example |
| Q067–Q070 | Unsupported on scoped page | Universal embedding dimension, token limit, cosine cutoff, GPU requirement |
| Q071–Q074 | Supported | ConfigMap purpose, size, data/binaryData, envFrom |
| Q075–Q078 | Unsupported on scoped page | Key rotation, TTL, admission limit, etcd replication |
| Q079–Q082 | Supported | Qdrant points/payload, dense/sparse/multivectors, payload filters, RRF/DBSF |
| Q083–Q086 | Unsupported on scoped page | Maximum dimensions, replication factor, p99 guarantee, at-rest encryption |
| Q087–Q090 | Supported | Compose dependency order, readiness distinction, healthcheck gating, dependent restart |
| Q091–Q094 | Unsupported on scoped page | Global readiness timeout, max dependency count, service_started retry behavior, global healthcheck interval |
| Q095–Q098 | Supported | OpenTelemetry signal purpose, supported categories, definition, proposal-stage signals |
| Q099–Q102 | Unsupported on scoped page | Trace sampling default, metrics retention, baggage payload maximum, exporter network port |
| Q103–Q106 | Supported | Prometheus time series, metric/label identity, label-change cardinality, sample fields |
| Q107–Q110 | Unsupported on scoped page | Label-count cap, default scrape interval, retention, PromQL sample ceiling |
| Q111–Q114 | Supported | Index performance/trade-off, maintenance/planner, DML/joins, B-tree equality/range support |
| Q115–Q118 | Unsupported on scoped chapter | Index-count cap, fillfactor default, foreign-key index creation, fixed scan selectivity cutoff |

## Source grouping

Fold A calibration sources: FastAPI, Sentence Transformers, Docker Compose, OpenTelemetry. Fold A test sources: Kubernetes, Qdrant, Prometheus, PostgreSQL. Fold B reverses those groups. Each fold has 16 positive and 16 unsupported prompts on both sides. Each external source is held out once.

## Important limitations

1. “Unsupported” applies only to the named page/chapter and declared 14-document corpus. The requested fact may be covered elsewhere, in another version, or in deployment-specific material.
2. Positive labels each use one grade-3 span. A single span may not capture every valid evidence passage or multi-part answer requirement.
3. Exact substring validation does not prove that independent reviewers agree the span is best or that a generated answer would be fully entailed.
4. The corpus now has eight external documents, but four documents per fold side and 16 examples per class remain small. Confidence intervals and further source-family replication are still needed.
5. All 64 rows in both blinded worksheets (`HUMAN_QREL_REVIEWER_1.csv` and `HUMAN_QREL_REVIEWER_2.csv`) remain `pending`. A human reviewer must complete the worksheets before these qrels are promoted.
6. The blinded reviewer files intentionally omit provisional labels and evidence to reduce anchoring. `HUMAN_QREL_REVIEW.csv` remains as an unblinded model-qrel audit ledger only; it is not the primary human-review form.
