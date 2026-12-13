# Bounded query-refinement evaluation

Dataset: `4.0.0`
Split: `test`
Queries: 32 (16 answerable, 16 unanswerable)
Refinement model: `openai/gpt-oss-120b`
Max alternatives: 2
Completion token budget: 1024

## Paired strategy comparison

| Metric | Hybrid RRF | Hybrid RRF + refinement | Delta |
|---|---:|---:|---:|
| hit_at_5 | 0.938 | 0.938 | +0.000 |
| recall_at_10 | 1.000 | 0.938 | -0.062 |
| ndcg_at_10 | 0.910 | 0.914 | +0.004 |
| mrr | 0.882 | 0.906 | +0.024 |
| Latency (median / p95) | 31.8 / 34.5 ms | 11438.7 / 14037.7 ms | — |

## Runtime budgets and observed calls

- Baseline retrieval executions: 32
- Refined retrieval executions: 96
- Query-refinement model calls: 32
- Configured maximum retrieval executions per query: 3

## Interpretation limits

Quality metrics are macro-averaged over answerable queries only. Unanswerable-query candidate counts are reported separately; retrieval returning candidates does not mean those candidates support an answer. Dataset relevance labels retain their existing provisional status. This run does not calibrate or enable the evidence sufficiency gate, and one run is not a production latency/SLO measurement.

See the JSON report for per-query rankings, metrics, and timings.
