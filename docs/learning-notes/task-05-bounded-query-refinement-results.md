# Task 05 — bounded query refinement: evaluation outcome

## Paired evaluation results — dataset v4

Both the calibration and held-out test splits were evaluated with the same frozen configuration: `openai/gpt-oss-120b`, 1,024 max completion tokens, two alternatives, candidate depth 10, and one refinement call per query. Each split contained 32 queries (16 answerable, 16 unanswerable). The v4 labels retain their project-authored provisional status.

| Split / metric | Hybrid RRF | RRF + refinement | Change |
|---|---:|---:|---:|
| Calibration Hit@5 | 1.000 | 1.000 | 0.000 |
| Calibration Recall@10 | 1.000 | 1.000 | 0.000 |
| Calibration nDCG@10 | 0.900 | 0.931 | +0.031 |
| Calibration MRR | 0.865 | 0.906 | +0.042 |
| Test Hit@5 | 0.938 | 0.938 | 0.000 |
| Test Recall@10 | 1.000 | 0.938 | -0.062 |
| Test nDCG@10 | 0.910 | 0.914 | +0.004 |
| Test MRR | 0.882 | 0.906 | +0.024 |

The held-out ranking changes are marginal and mixed: Hit@5 did not improve, Recall@10 fell by 6.2 percentage points, and nDCG@10 improved by only 0.004. Median latency increased from 31.8 ms to 11.44 seconds; p95 increased from 34.5 ms to 14.04 seconds. Refinement made 32 model calls and 96 underlying retrieval executions on the test split. All 16 unanswerable test queries still returned candidates under both methods, so refinement did not improve the evidence-answerability distinction.

**Decision:** the implementation is retained as an opt-in experimental component, but it is not wired into the default answer or retrieval path. The small held-out ranking change does not justify the latency cost, and it does not satisfy the intended quality/latency exit criterion for adopting refinement as the default retrieval strategy. Do not configure or infer an evidence-gate threshold from these results.

Reproducible reports:

- Calibration: `experiments/retrieval/query_refinement_v4_calibration_results.md` and `query_refinement_v4_calibration_results.json`.
- Held-out test: `experiments/retrieval/query_refinement_v4_test_results.md` and `query_refinement_v4_test_results.json`.

## Final offline verification

The full local repository suite passes with 220 tests. Ruff, compileall, pip check, and `git diff --check` also pass. The smoke evaluation, calibration evaluation, and held-out test are live Groq calls and may incur usage charges. The reports preserve per-query results and the existing qrel caveat.
