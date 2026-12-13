# Task 06 — end-to-end answer evaluation

**Status: end-to-end evaluator, both full source-holdout runs, and pooled operational report completed.**
**Last updated:** 2026-12-13

## Scope and evaluation design

Task 06 adds an end-to-end evaluation runner at
`experiments/generation/run_answer_evaluation.py`. It measures the existing
pipeline without changing application defaults:

`Retrieval → EvidenceSufficiencyGate → bounded evidence context → structured answer generation → citation validation → semantic claim verification`.

The runner uses retrieval dataset v4 and its source-group folds. For each fold,
the RRF evidence-gate threshold is selected using the complete 32-query
calibration group, then applied unchanged to the separate test source group.
The threshold is instantiated only in the evaluation process. No production
thresholds are written.

Per-query output includes the expected answerability label, answered/abstained/
error outcome, gate decision, cited chunk IDs, citation-validation state,
semantic verdicts, provider call counts, retrieval results, stage latency, and
error details. The report summarizes answerability and abstention metrics,
citation precision/recall against annotated source spans, semantic verdict
counts, provider errors, and latency percentiles.

The evaluation-only context limit can be adjusted with
`--max-context-characters` (default 12,000). The report records the context
and completion-token limits used by the run. Each completed test query is
persisted to an atomic checkpoint beside the selected JSON report. Re-running
the same command resumes unfinished query IDs; the checkpoint validates the
dataset hash, fold, models, embedding configuration, and token/context limits.
Use `--fresh` to deliberately restart a run from zero.

After both complete fold reports exist, the out-of-fold summarizer validates
the expected disjoint query sets and computes pooled 64-query metrics:

```bash
.venv/bin/python -m experiments.generation.summarize_answer_evaluation_folds \
  --fold-a-json experiments/generation/answer_evaluation_v4_fold_a_gpt_oss20b_results.json \
  --fold-b-json experiments/generation/answer_evaluation_v4_fold_b_gpt_oss20b_results.json \
  --output-json experiments/generation/answer_evaluation_v4_out_of_fold_results.json \
  --output-md experiments/generation/answer_evaluation_v4_out_of_fold_results.md
```

## Live pilot results

These runs use source-holdout fold A. They are smoke/pilot samples, not the
complete 32-query held-out evaluation.

### Eight-query pilot — GPT-OSS 20B

Configuration: 8 queries (4 answerable, 4 unanswerable), 12,000-character
default context, 512 answer completion tokens, 512 verifier completion tokens.
The same model was used for generation and verification.

| Metric | Result |
|---|---:|
| Successful-decision accuracy | 0.857 |
| Balanced accuracy on successful decisions | 0.833 |
| Pipeline errors | 1 of 8 |
| Answered / abstained | 2 / 5 |
| Answered precision / recall / F1 | 1.000 / 0.667 / 0.800 |
| False acceptance rate | 0.000 |
| False abstention rate, including errors | 0.500 |
| Citation precision | 1.000 (3 of 3 cited chunks) |
| Citation recall against gold spans | 0.500 (2 of 4 spans covered) |
| Semantic claims checked | 2; both model-judged supported |
| Held-out gate balanced accuracy | 0.750 |
| Retrieval median latency | 47.3 ms |
| Generation provider median latency | 24.78 s |
| Semantic-verification median latency | 6.63 s |
| End-to-end p95 latency | 34.26 s |

The one provider failure occurred on an answerable query after the gate allowed
generation. Groq rejected the response because the model reached the
512-token completion limit before producing a valid strict-JSON document.
That request is counted as a pipeline error, not silently relabeled as an
abstention.

Detailed output:
- `experiments/generation/answer_evaluation_v4_8query_gpt_oss20b_results.json`
- `experiments/generation/answer_evaluation_v4_8query_gpt_oss20b_results.md`

### Four-query follow-up — GPT-OSS 20B with a larger answer budget

Configuration: 4 queries (2 answerable, 2 unanswerable), 8,000-character
context, 1,024 answer completion tokens, and 512 verifier completion tokens.

| Metric | Result |
|---|---:|
| Answered / abstained | 1 / 3 |
| Pipeline errors | 0 of 4 |
| Successful-decision accuracy / balanced accuracy | 0.750 / 0.750 |
| Citation precision / recall | 1.000 / 0.500 |
| Semantic claims checked | 1; model-judged supported |
| Generation provider latency | 1.10 s |
| Semantic-verification latency | 0.92 s |
| End-to-end median / p95 | 34.6 ms / 2.03 s |

The low end-to-end median is expected because three requests were stopped by
the evidence gate and did not invoke either model. This four-query run shows
that the larger completion budget avoided the token-cap error on the one
generation call it exercised; it is not enough to establish a general model
reliability rate.

Detailed output:
- `experiments/generation/answer_evaluation_v4_4query_gpt_oss20b_1024_results.json`
- `experiments/generation/answer_evaluation_v4_4query_gpt_oss20b_1024_results.md`

### Provider compatibility diagnostic

A four-query run using the Qwen 3.8 27B model selected by the local
`GROQ_MODEL` failed on its one generation request with Groq
`json_validate_failed`; it returned output that did not satisfy the strict
JSON Schema request. This is recorded as a provider/model compatibility
failure for that prompt and run, not a reason to weaken structured-output
validation. The local `.env` and default model configuration were not changed.

A separate four-query run with GPT-OSS 120B completed the same end-to-end path
with one generated and semantically verified answer and no pipeline errors.
It remains a smoke test only.

## Gate calibration diagnostic

On fold A, the 32-query calibration group produced an in-sample best RRF
threshold of `0.03239446668849102`, with balanced accuracy `0.65625`
(answerable acceptance `0.875`; unanswerable rejection `0.4375`). The
calibration score ranges overlap and are not separable in the desired
direction. On the eight-query pilot, the unchanged threshold achieved
balanced accuracy `0.750` (answerable acceptance `0.750`; unanswerable
rejection `0.750`).

These are small, provisional diagnostics. **Do not copy this threshold into
runtime configuration.** The application evidence gate remains unconfigured
and fail-closed.

## Full two-fold held-out benchmark

Both complete 32-query source-holdout folds ran with the same configuration:
GPT-OSS 20B for both answer generation and semantic verification, an
8,000-character evidence context, a 1,024-token answer completion budget, and
a 512-token verifier completion budget. Each fold used its own 32-query
calibration group and separate held-out source group. All 64 held-out query IDs
were evaluated and are present in the fold reports.

| Metric | Fold A | Fold B |
|---|---:|---:|
| Test queries | 32 | 32 |
| Answerable / unanswerable | 16 / 16 | 16 / 16 |
| Answered / abstained / errors | 11 / 18 / 3 | 1 / 4 / 27 |
| Successful-decision accuracy | 0.931 | 1.000* |
| Successful-decision balanced accuracy | 0.923 | 1.000* |
| Citation precision | 1.000 (13/13) | 0.000 (0/2) |
| Evidence-span recall | 0.688 (11/16) | 0.000 (0/16) |
| Held-out evidence-gate balanced accuracy | 0.719 | 0.625 |
| Retrieval median latency | 38.7 ms | 45.2 ms |

*Fold B's answerability scores are based on only five completed decisions. Its
other 27 requests failed after the Groq account reached the GPT-OSS 20B daily
token allowance. The five-case accuracy is not a reliable estimate of model
quality.

### Pooled 64-query operational summary

| Metric | Result |
|---|---:|
| Held-out queries | 64 (32 answerable, 32 unanswerable) |
| Answered / abstained / pipeline errors | 12 / 22 / 30 |
| Completed answer/abstention decisions | 34 / 64 (0.531) |
| Successful-decision accuracy | 0.941 |
| Balanced accuracy on successful decisions | 0.929 |
| False acceptance rate | 0.000 |
| False abstention rate, counting errors as no answer | 0.625 |
| Citation precision | 0.867 (13/15 cited chunks) |
| Evidence-span recall | 0.344 (11/32 spans covered) |
| LLM verifier claims marked supported | 12/12 |
| Evidence-gate balanced accuracy | 0.672 |
| Retrieval failures | 0/64 |

The answer/abstention balanced accuracy is conditional on the 34 completed
decisions and must not be read as 64-query answer quality. The 25 quota errors
materially reduce the pipeline decision-completion rate and contaminate any
fold-to-fold generation comparison. The pooled gate diagnostic is based on
retrieval decisions for all 64 queries (no retrieval failures); it remains a
separate evaluation result, not a production threshold recommendation.

### Provider quota and error analysis

Fold A recorded three pipeline errors: one generation-provider JSON-schema
failure and two semantic-verification failures (one JSON-schema token-limit
failure and one truncated verifier completion). Fold B recorded 27 errors:
two structured-output/verification failures and 25 generation-provider errors
after Groq rejected requests for exceeding the GPT-OSS 20B daily token quota.
Across both folds, that is 30 pipeline errors: 26 in generation and four in
semantic verification. The daily quota was reached during the sequential
64-query run; later fold-B requests could not complete generation. This is an
observed provider-capacity failure, not missing or skipped dataset rows.

The Groq adapter now detects daily-token-limit responses separately from
transient 429 responses, avoids short retries that cannot clear a daily quota,
uses the provider-reported reset interval to suppress duplicate calls from the
same provider instance, and redacts provider organization identifiers from
error text. Ordinary transient rate limits retain bounded retry behavior.
These adapter changes are covered by unit tests; they do not retroactively
change the already-recorded benchmark observations.

### Gate calibration and held-out decision results

| Fold | Calibration threshold | Calibration balanced accuracy | Held-out balanced accuracy | Answerable acceptance | Unanswerable rejection |
|---|---:|---:|---:|---:|---:|
| Fold A | 0.0323944667 | 0.656 | 0.719 | 0.875 | 0.563 |
| Fold B | 0.0322622615 | 0.719 | 0.625 | 1.000 | 0.250 |

Pooled out-of-fold gate balanced accuracy is 0.672 (answerable acceptance
0.938; unanswerable rejection 0.406). The folds use their own calibration
thresholds; raw RRF scores are not pooled or recalibrated. The score ranges
overlap, and the false-acceptance behavior on unanswerable queries is too high
to promote this policy. **Neither threshold is written to application
configuration.** The production evidence gate remains unconfigured and
fail-closed.

### Latency

Pooled retrieval latency was 47.1 ms mean, 42.7 ms median, and 89.5 ms p95
across 64 queries. Generation-provider latency was 14.61 s mean, 1.14 s
median, and 29.96 s p95 across 49 recorded calls. Semantic-verification
latency was 9.72 s mean, 9.92 s median, and 27.11 s p95 across 16 calls.
End-to-end latency was 13.67 s mean, 221 ms median, and 36.88 s p95 across
all 64 queries. The daily-quota failures contribute to these measurements;
they are not steady-state latency estimates.

Detailed outputs:
- `experiments/generation/answer_evaluation_v4_fold_a_gpt_oss20b_results.json`
- `experiments/generation/answer_evaluation_v4_fold_a_gpt_oss20b_results.md`
- `experiments/generation/answer_evaluation_v4_fold_b_gpt_oss20b_results.json`
- `experiments/generation/answer_evaluation_v4_fold_b_gpt_oss20b_results.md`
- `experiments/generation/answer_evaluation_v4_out_of_fold_results.json`
- `experiments/generation/answer_evaluation_v4_out_of_fold_results.md`

The out-of-fold summarizer verifies the two exact, disjoint held-out query
sets, dataset labels and source scopes, and identical model/evaluation
settings. It aggregates raw counts rather than averaging fold percentages and
explicitly flags daily token-quota contamination.

## Interpretation limits

Dataset v4 contains provisional answerability labels and annotated source
evidence spans, but it does **not** contain canonical natural-language answer
keys. Therefore:

- Answerability accuracy measures whether the system answered or abstained;
  it does not measure exact answer correctness, factual completeness, or
  answer quality.
- Citation precision/recall measure agreement with the annotated source spans;
  they do not establish that every sentence is factually correct.
- Semantic-verification verdicts are judgments from an LLM, not independent
  human labels or proof of truth.
- The v4 labels are project-authored and AI-audited, not independently
  human-annotated.
- The full benchmark used the same model for answer generation and verification,
  so correlated model errors remain possible. Fold B also hit a provider daily
  token allowance; its answer and citation metrics are not a clean model-quality
  comparison.
- The RRF threshold is an evaluation-only diagnostic and has not been
  promoted to a production gate policy.

A defensible exact-answer correctness benchmark requires canonical answer
criteria (or independently reviewed reference answers) and a representative,
fully completed held-out run.

## Offline validation

The implementation passed the repository's offline checks after the final
code changes:

- 235 repository tests passed.
- Full-repository Ruff check passed.
- `compileall` passed for backend, experiments, and tests.
- `pip check` reported no broken requirements.
- `git diff --check` passed.

The full offline checks are repeatable with `pytest`, Ruff, `compileall`,
`pip check`, and `git diff --check` from the repository root.
