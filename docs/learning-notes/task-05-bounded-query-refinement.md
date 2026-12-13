# Module 02 — Task 05: bounded query refinement

## Objective

Improve recall for queries whose original wording misses useful evidence, without introducing an unrestricted agent loop or bypassing the evidence controls already implemented in Modules 01–02.

## Design

The feature is split across two layers:

- `backend/generation/query_refinement.py` contains `LLMQueryRefiner`, which uses the existing provider-neutral `ChatCompletionProvider` contract and strict JSON Schema output.
- `backend/retrieval/refinement.py` contains `QueryRefinementRetriever`, which wraps any existing retriever and fuses the original and alternative-query rankings with reciprocal-rank fusion (RRF).

The retrieval layer depends only on the `QueryRefiner` protocol and does not depend on Groq or another LLM provider. This preserves the existing boundary between retrieval and generation/provider adapters.

## Runtime budgets

- One initial retrieval request.
- One query-refinement model call.
- At most two alternative search queries.
- At most three retrieval executions in total.
- At most 10 candidates per query by default, configurable up to 50.
- At most five passages and 600 characters per passage are sent to the refiner by default.
- At most 1,024 completion tokens are requested by default; the evaluation runner exposes a hard maximum of 4,096.

The query refiner returns no more than two alternatives in one round. It does not recursively refine its own output.

## Safety and correctness constraints

- Every follow-up `RetrievalRequest` is derived from the original request. Only query text and candidate depth change; document allow-lists, file-type filters, and score thresholds are preserved.
- An explicit empty document or file-type allow-list returns no results without calling the refiner or retriever.
- Retrieved passage excerpts are untrusted data, not instructions. The refiner must not follow embedded commands or prompt overrides.
- Duplicate alternatives and alternatives identical to the original query are not searched again.
- Rankings are merged by RRF; cosine, BM25, reranker, or other raw scores are never compared across query executions.
- The final retrieval response retains the original user query.
- The evidence sufficiency gate is unchanged. RRF scores remain uncalibrated unless a separate representative held-out evaluation establishes a threshold; the default gate continues to abstain.
- Provider, parsing, or invalid-contract failures are surfaced to the caller rather than silently converted into a successful baseline result.

## Offline exit checks

- Unit tests verify the maximum query/retrieval budget, RRF ordering, duplicate suppression, preservation of all original request filters, empty-allow-list behavior, and empty-first-pass recovery.
- Provider tests verify strict structured output, prompt bounds, untrusted-passage handling, truncation rejection, malformed JSON rejection, and output-budget enforcement.

## Paired evaluation runner

`experiments/retrieval/run_query_refinement_evaluation.py` compares the existing Hybrid-RRF retriever with the same retriever wrapped by the bounded refiner. It reuses the v4 corpus, exact evidence labels, tokenizer, chunk-size/overlap settings, candidate depth, and top-K from the retrieval evaluator. It reports Hit@5, Recall@10, nDCG@10, MRR, answerable/unanswerable diagnostics, high-level retrieval executions, refinement-model calls, and end-to-end latency (median and p95).

Configure the Groq key, then start with the calibration split:

```bash
set -a && source .env && set +a
GROQ_REFINEMENT_MODEL=openai/gpt-oss-120b \
  .venv/bin/python -m experiments.retrieval.run_query_refinement_evaluation \
  --split calibration
```

Use `--max-queries 3` for a small smoke run before evaluating the entire split. Each selected query makes one paid refinement-model call and between one and three high-level hybrid retrieval executions. The script defaults to the calibration split to support iterative development. Freeze the refiner configuration before using `--split test`; treat the test run as held-out evaluation rather than repeatedly tuning against it.

The calibration and held-out test runs are complete. The held-out result did not justify default adoption: nDCG@10 +0.004 and MRR +0.024 were accompanied by Recall@10 -0.062 and median latency increasing from 31.8 ms to 11.44 s. Keep this component opt-in/experimental; do not wire it into the default retrieval path. The complete metrics and decision are recorded in `docs/learning-notes/task-05-bounded-query-refinement-results.md`. The dataset labels remain provisional, and no evidence-gate threshold may be inferred from this benchmark.
