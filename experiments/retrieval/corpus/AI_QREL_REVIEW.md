# AI source-grounded qrel audit — dataset v4

Audit date: 2026-12-06  
Auditor: GPT-6 (AI; not a human reviewer)  
Status: completed AI-only source audit; independent human annotation was not performed

## Scope and method

All 64 external questions in evaluation_dataset_v4.json were checked against the exact pinned local source snapshot named by each row. The review considered the complete requested fact, not merely keyword overlap. Positive judgments include the exact source passage used as evidence. Negative judgments include a source-scoped explanation and do not claim that the fact is absent from all documentation or every version.

The audit is recorded row by row in AI_QREL_REVIEW.csv. Source URLs, immutable commit IDs, query text, source paths, and fold assignments are retained in that file. The script `experiments/retrieval/create_ai_qrel_review.py` serializes the recorded GPT-6 judgments into CSV; it does not make a live LLM/API call. The mechanical validator is `experiments/retrieval/validate_ai_qrel_review.py`.

## Results

| Result | Count |
|---|---:|
| External questions audited | 64 |
| Supported | 32 |
| Unsupported on the pinned page/chapter | 32 |
| Partial | 0 |
| Exact evidence quotes resolving in normalized source text | 32 / 32 |
| Disagreements with the current provisional v4 labels | 0 |
| Validation issues | 0 |

All eight sources have four supported and four unsupported questions. The AI audit agrees with the current provisional labels; it did not identify a label change that can be justified from these pinned source snapshots.

## Ambiguities and traps checked

- **Q067 — Sentence Transformers:** the usage example reports an output shape of [3, 384] for one model. That is not a universal dimension requirement.
- **Q076 — Kubernetes ConfigMaps:** the page mentions TTL-based cache propagation, but supplies no numeric default TTL for a ConfigMap object.
- **Q081 — Qdrant:** the README lists should, must, and must_not as filter clauses. The question calls them logical operators, which is less precise terminology.
- **Q091 — Docker Compose:** the example's timeout: 10s belongs to a database healthcheck, not a global dependency-readiness timeout.
- **Q093 — Docker Compose:** the example's retries: 5 belongs to a database healthcheck, not to service_started dependency retries.
- **Q094 — Docker Compose:** the example sets interval: 10s for one healthcheck; it does not establish a universal default when the field is omitted.
- **Q112 — PostgreSQL:** index maintenance is automatic after table modifications, but index use remains conditional on the query planner estimating it to be more efficient than a sequential scan.
- **Q113 — PostgreSQL:** the chapter expressly names UPDATE and DELETE with search conditions and join searches. It does not claim every INSERT is accelerated.
- **Q117 — PostgreSQL:** the chapter's automatic index creation discussion concerns unique constraints and primary keys, not every foreign-key referencing column.

## Validation

~~~bash
.venv/bin/python -m experiments.retrieval.create_ai_qrel_review
.venv/bin/python -m experiments.retrieval.validate_ai_qrel_review
~~~

The validator checks all expected query IDs, duplicates and omissions, immutable source metadata, query text, answerability/grade consistency, and exact supported-evidence spans in the normalized source. It also compares AI judgments with the existing provisional labels.

## Important methodological limitation

This is an AI source-grounded review, not two independent human reviews. It does not measure inter-annotator agreement, eliminate model-judgment error, or establish externally verified gold labels. The optional blinded human worksheets are outside the active project workflow and may remain pending. Do not describe this report as human review.

The qrels remain provisional AI-audited research labels. Keep `EvidenceSufficiencyGate` thresholds unconfigured until a sufficiently representative untouched test set demonstrates an acceptable false-acceptance/false-abstention trade-off. This restriction comes from the measured evaluation risk and limited corpus size, not from a missing human-review step.