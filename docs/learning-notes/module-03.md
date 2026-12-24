# Module 03 — RAG evaluation and quality

## Objective

Evaluate retrieval and generated answers with reproducible, source-grounded
datasets. Report faithfulness, relevance, context quality, answer correctness,
abstention behavior, model/provider failures, and evaluation cost separately.
This module is an offline experiment layer; it must not become part of the
production API request path.

## Architecture boundary

- The production application continues to use the existing provider-neutral
  generation and retrieval contracts.
- Ragas and its transitive dependencies are installed only in `.venv-eval`,
  from `requirements-evaluation.txt`.
- The production `.venv` and `requirements.txt` remain unchanged by this module.
- Evaluation inputs are exported records containing the question, generated
  response, exact retrieved context passages, and provenance. Source-text
  sidecars belong under the git-ignored `experiments/evaluation/ragas/runs/`
  directory; evaluation runners must not persist credentials in reports.
- Evaluation results are diagnostics, not automatic permission to change the
  runtime evidence gate. Any calibration requires an untouched, independently
  reviewed holdout and a separate explicit validation decision.

## Task 16.1 — Isolated Ragas environment

**Status: complete.**

The direct evaluation dependency is pinned to `ragas==0.4.4`; the resolved
transitive dependencies are captured in `requirements-evaluation.lock.txt`.
Create a dedicated Python 3.13 environment from the repository root:

```bash
python3 -m venv .venv-eval
.venv-eval/bin/python -m pip install --upgrade pip
.venv-eval/bin/python -m pip install -r requirements-evaluation.lock.txt
.venv-eval/bin/python -c "import ragas; print(ragas.__version__)"
```

The virtual environment is git-ignored. Do not add Ragas, LangChain, or its
transitive packages to `requirements.txt` or the production image as part of
this task. Ragas 0.4 uses collection metrics and the `await metric.ascore(...)`
interface; implementation tasks must use the v0.4 API rather than deprecated
v0.3 sample/metric APIs. The local verification used Python 3.13.9 and Ragas
0.4.4; `ragas` and the five planned collection metric classes imported
successfully, `pip check` reported no broken requirements, and Ruff plus
compile checks passed. The production `.venv` was checked separately and does
not contain Ragas, OpenAI, or LangChain.

## Dataset audit and reference-answer gap

The current `experiments/retrieval/evaluation_dataset_v4.json` contains 118
queries over 14 pinned documents: 54 development, 32 calibration, and 32 test
queries. Across all rows, 58 are labelled answerable and 60 unanswerable. The
64 externally sourced rows are split evenly between calibration and test and
have source-grounded AI qrel audits. Those audits are provisional labels, not
independent human-verified gold truth.

Dataset v4 has no canonical natural-language reference answers. Its supported
records include exact supporting source spans, and unsupported records include
an unanswerable reason, but neither should be silently converted into a gold
answer. Before enabling reference-based Ragas metrics, add a separately
versioned, source-grounded reference-answer set with source/provenance and exact
supporting spans, then review it independently. Do not ask the same evaluation
model to invent references and then score itself against them.

For unsupported questions, evaluate the system's abstention decision and
abstention reason separately. Do not treat an empty response or a generic
"not found" string as a normal reference answer for context recall or answer
correctness.

## Metric plan

| Metric | Required signal | Current data readiness |
|---|---|---|
| Faithfulness | Response and exact retrieved contexts | Implemented for completed answer records; abstentions are excluded |
| Answer relevancy | User question and response | Can be evaluated on completed answer records |
| Context precision | Retrieved contexts and reference answer | Blocked on reviewed reference answers |
| Context recall | Retrieved contexts and reference answer | Blocked on reviewed reference answers |
| Answer correctness | Response and reference answer | Blocked on reviewed reference answers |
| Abstention quality | Answerability label, response status, reason | Use deterministic project-specific metrics alongside Ragas |

Ragas scores are model-assisted measurements and can be noisy or correlated
with the generation model. Preserve raw per-case scores and reasons, record the
judge model/provider, distinguish provider errors from low scores, and report
coverage alongside every aggregate. Never average failed or missing scores as
zero without explicitly labeling that policy.

## Task sequence

| Task | Scope | Exit evidence |
|---|---|---|
| 16.1 | Isolated Ragas dependencies | Complete — dedicated environment imports pinned Ragas; production dependencies remain unchanged |
| 16.2 | Groq judge-model adapter | Complete — deterministic transport tests and one live structured-output smoke test |
| 16.3 | Faithfulness | Complete — exact-context export, deterministic tests, and a one-sample live metric pilot |
| 16.4 | Context precision and recall | Reviewed reference-answer dataset and metric input validation |
| 16.5 | Answer relevancy and correctness | Metric-specific fixtures, judged examples, and abstention separation |
| 16.6 | Reporting | Per-case JSON and Markdown summaries with coverage and errors |
| 16.7 | Regression tests | Offline deterministic tests; no network/API calls in the default test suite |

## Task 16.2 — Groq judge-model adapter

**Status: complete.**

`experiments/evaluation/ragas/groq_judge.py` builds a Ragas v0.4 LLM wrapper
with `ragas.llms.llm_factory` and the asynchronous OpenAI SDK pointed at
Groq's OpenAI-compatible base URL. The `provider="openai"` argument selects
the SDK adapter; the actual request URL remains `https://api.groq.com/openai/v1`.

The factory reads `GROQ_API_KEY` without printing or persisting it. Model
selection precedence is explicit argument, `RAGAS_GROQ_MODEL`,
`GROQ_VERIFIER_MODEL`, `GROQ_MODEL`, then `openai/gpt-oss-120b`. Request timeout
is bounded and retries default to zero to avoid repeatedly spending quota on a
daily-limit failure. The caller must close the returned client or use the
judge as an async context manager.

The adapter accepts an injected `httpx.AsyncClient` for deterministic
transport tests. Twelve adapter tests passed, covering the mocked
chat-completions URL, bearer authentication, model ID, JSON response mode,
parsed response, model precedence, missing credentials, and invalid timeout
and retry budgets. One live Groq smoke request also succeeded using the
configured `qwen/qwen3.8-27b` model and returned valid structured output. The
live request used one small completion; no full Ragas dataset evaluation has
been run yet.

## Task 16.3 — Faithfulness metric

**Status: complete.**

`experiments/evaluation/ragas/faithfulness.py` defines a versioned input contract
that preserves the exact bounded evidence passages consumed by
`AnswerGenerationService`, including evidence IDs, source filenames, page
numbers, rank, and text. The answer supplied to Ragas is the newline-separated
text of the verified answer claims. Only `status="answered"` records with
non-empty claims and at least one exact retrieved passage are exported;
abstentions and pipeline failures are outside the faithfulness metric's domain.

The existing `experiments/generation/run_answer_evaluation.py` supports the
opt-in `--faithfulness-inputs-jsonl` option. It writes a local JSONL sidecar with
run metadata and one record per eligible answer. The sidecar contains source
passage text and is excluded from Git by `.gitignore`. Exports are tied to the
dataset hash, fold, query IDs, embedding model, answer/verifier models, and context bounds.
When a checkpoint is resumed, previously completed answered rows must already
have matching sidecar exports; otherwise the run fails rather than silently
reconstructing or omitting contexts. Use a new sidecar path for each `--fresh`
run.

Run Ragas scoring from the evaluation environment:

```bash
set -a && . ./.env && set +a
.venv-eval/bin/python -m experiments.evaluation.ragas.run_faithfulness \
  --inputs experiments/evaluation/ragas/runs/faithfulness_inputs.jsonl \
  --output experiments/evaluation/ragas/runs/faithfulness_scores.json
```

Scoring is sequential and bounded. Provider failures and invalid/non-finite or
out-of-range scores are recorded as statuses, never silently converted to
zero. The output contains per-sample scores, coverage, judge model, and the
input run metadata. The production application and its runtime dependencies
are unchanged.

### Pilot result

A four-query `fold_a` smoke run on 2026-12-24 completed without pipeline errors:
2 answerable and 2 unanswerable questions, 1 answer delivered and 3 abstentions.
The one delivered answer (Q072) was scored by Ragas Faithfulness using the
configured Groq judge model `qwen/qwen3.8-27b`: score **1.0**, 1 scored sample,
0 errors. The three abstentions were correctly excluded. This is a one-sample
integration smoke test only; it is not a representative quality estimate,
independent factual verification, or evidence for configuring the runtime
evidence gate.


## Production safety gate

No Ragas metric or aggregate from the current small/provisional corpus may
configure the production evidence gate. Keep the current fail-closed runtime
behavior until a larger untouched document-level holdout, independent review,
and threshold-risk analysis demonstrate acceptable false-acceptance risk.