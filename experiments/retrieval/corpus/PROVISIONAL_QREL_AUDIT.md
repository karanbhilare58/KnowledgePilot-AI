# Provisional external qrel audit

Audit date: 2026-12-05  
Auditor: model-only source consistency review  
Status: provisional; independent human review remains pending

## Scope

This audit checks whether each external positive label points to an exact passage in its declared source, whether the passage directly relates to the question, and whether each negative asks for a specific value or guarantee not stated on its scoped source page. It is a single model review, not an independent annotator, does not establish inter-annotator agreement, and must not be described as human review.

## Summary

| Source document | Positive labels | Negative labels | Positive evidence check | Negative scope check |
|---|---:|---:|---|---|
| FastAPI dependencies | 4 | 4 | Four exact spans; direct dependency-injection behavior | Pool size, cancellation timeout, retry count, and per-request call limit are not specified on this page |
| Sentence Transformers usage | 4 | 4 | Four exact spans; direct bi-encoder/query encoding behavior | No universal vector dimension, universal token limit, cosine cutoff, or required GPU model is specified |
| Kubernetes ConfigMaps | 4 | 4 | Four exact spans; direct ConfigMap behavior | No key-rotation interval, ConfigMap TTL, admission-controller pair limit, or etcd replica count is specified |
| Qdrant README | 4 | 4 | Four exact spans; direct vector/payload/hybrid-search behavior | No default maximum dimensionality, default replication factor, p99 latency guarantee, or default at-rest encryption algorithm is specified |
| **Total** | **16** | **16** | **16/16 exact source spans resolve** | **16 source-scoped negatives reviewed** |

The evidence resolver additionally confirms that every positive span exists exactly once in the normalized source text and is contained by at least one generated chunk. The split validator ensures that calibration and test questions are scoped to disjoint source documents.

## Item-level review

| Query IDs | Provisional judgment | Review note |
|---|---|---|
| Q055–Q058 | Supported | FastAPI passages describe declared dependencies, request-time dependency execution, reusable `Annotated` aliases, and OpenAPI integration |
| Q059–Q062 | Unsupported on scoped page | The four questions request database pool sizing, dependency timeout behavior, retry counts, and a maximum per-request dependency-call count; none is stated on this tutorial page |
| Q063–Q066 | Supported | Sentence Transformers passages describe supported input modalities, two-stage bi-encoder/cross-encoder retrieval, `encode_query`, and `model.encode(sentences)` |
| Q067–Q070 | Unsupported on scoped page | The guide does not establish a universal embedding dimension, universal encode token limit, minimum cosine threshold, or required GPU model |
| Q071–Q074 | Supported | Kubernetes passages describe configuration/code separation, the 1 MiB limit, `data` versus `binaryData`, and `envFrom` key import behavior |
| Q075–Q078 | Unsupported on scoped page | The ConfigMap page does not set encryption-key rotation, ConfigMap TTL, admission-controller key-count limit, or etcd replica count |
| Q079–Q082 | Supported | Qdrant passages directly describe points/payload, dense/sparse/multivectors, payload filter operators, and RRF/DBSF fusion |
| Q083–Q086 | Unsupported on scoped page | The README does not specify a default maximum vector dimensionality, default replication factor, p99 latency SLO, or at-rest encryption algorithm |

## Important limitations

1. “Unsupported” applies only to the named source page and declared benchmark corpus. The requested detail may be documented elsewhere, in a different product version, or in deployment configuration.
2. Positive labels use one grade-3 span per query. A single direct span may not capture every valid way to answer a broader question.
3. Exact substring validation proves that the cited text exists; it does not prove that independent reviewers agree it is the best passage or that a generated answer would be fully entailed by it.
4. The evaluator now uses two folds with reversed source groups: FastAPI/Sentence Transformers calibrate and Kubernetes/Qdrant test in Fold A; Fold B reverses them. Each index contains the six shared repository development documents plus only the two external documents assigned to that side. With only two external documents per side and eight positive/eight negative questions per side, threshold metrics remain high-variance.
5. All 32 `review_status` cells in `HUMAN_QREL_REVIEW.csv` remain `pending`. A human reviewer must complete them before these labels are promoted.