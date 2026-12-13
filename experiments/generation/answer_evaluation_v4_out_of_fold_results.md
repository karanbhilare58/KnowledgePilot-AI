# End-to-end answer evaluation — dataset v4 out-of-fold summary

- Timestamp (UTC): 2026-12-13T12:07:15.940206+00:00
- Queries: 64 (32 answerable, 32 unanswerable)
- Folds: 2 grouped source-holdout folds
- Answer model: `openai/gpt-oss-20b`
- Verifier model: `openai/gpt-oss-20b`

## Answerability and abstention

| Metric | Value |
|---|---:|
| Answered / abstained / errors | 12 / 22 / 30 |
| Completed answer/abstain decisions | 34 / 64 |
| Decision completion rate | 0.531 |
| Successful-decision accuracy | 0.941 |
| Balanced accuracy on successful decisions | 0.929 |
| False acceptance rate | 0.000 |
| False abstention rate, including errors | 0.625 |

## Citation alignment against annotated v4 evidence spans

| Metric | Value |
|---|---:|
| All-query citation precision | 0.867 |
| Answerable-query citation precision | 0.867 |
| Answerable-query citation recall | 0.344 |
| Relevant cited chunks / all cited chunks | 13 / 15 |
| Gold spans covered / total | 11 / 32 |
| Unanswerable queries with citations | 0 / 32 |

## Out-of-fold evidence-gate decisions

- Gate decisions scored: 64
- Retrieval failures excluded: 0
- Answerable acceptance: 0.938
- Unanswerable rejection: 0.406
- Balanced accuracy: 0.672

Each fold uses its own threshold selected from that fold's calibration sources. The out-of-fold result combines the decisions actually made under those two thresholds; it does not pool or recalibrate score values.

## Fold-specific calibration and held-out diagnostics

| Fold | Test queries | Calibration threshold | Held-out gate balanced accuracy |
|---|---:|---:|---:|
| fold_a | 32 | 0.032394 | 0.719 |
| fold_b | 32 | 0.032262 | 0.625 |

## Semantic verifier diagnostics

- Claims checked: 12
- Supported / contradicted / insufficient: 12 / 0 / 0
- These are LLM verifier judgments, not independent human labels.

## Latency

| Stage | Mean ms | Median ms | p95 ms | Samples |
|---|---:|---:|---:|---:|
| retrieval | 47.1 | 42.7 | 89.5 | 64 |
| generation_provider | 14613.9 | 1139.0 | 29962.8 | 49 |
| semantic_verification | 9720.6 | 9918.2 | 27107.3 | 16 |
| end_to_end | 13666.5 | 221.1 | 36884.5 | 64 |

**Quota warning:** provider daily-token-quota failures affected this run. Answerability and latency summaries are operational diagnostics, not an uncontaminated comparison of model quality across source folds.

- Provider calls — generation: 49; verification: 16
- Retrieval errors: 0
- Queries blocked by provider daily token quotas: 25
- Pipeline errors by stage: `{"generation_provider": 26, "semantic_verification": 4}`
- Pipeline error types: `{"GroqRateLimitError": 25, "GroqRequestError": 3, "SemanticVerificationError": 2}`

## Limitations

Dataset v4 provides provisional answerability labels and exact source evidence spans, but it does not provide canonical natural-language answer keys. Answerability accuracy therefore measures whether the pipeline answered or abstained, not exact answer wording or completeness. Citation precision/recall measure alignment with the annotated source spans, not full factual correctness. Semantic-verification verdicts are model judgments, not independent human labels. The v4 labels are project-authored and AI-audited; they are not independent human annotations. The RRF gate threshold is calibrated only inside this evaluation process and is not a production setting.

Answerability metrics evaluate answer-versus-abstain decisions, not exact answer correctness or completeness. Citation metrics measure overlap with provisional annotated source spans. Semantic verifier outcomes are model judgments. The v4 labels are project-authored and AI-audited, not independent human annotations. Neither fold threshold is a production configuration.

See the JSON report for the two fold details and all 64 per-query records.
