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
records include proposed source spans, but they are not canonical answer keys.
The Module 4 AI reviewer now creates a separate versioned reference set by
examining all 14 pinned source documents, writing source-grounded answers, and
checking every evidence quote against the exact source file. Its outputs record
the reviewer model, prompt hash/version, confidence and rationale. They are
AI-generated evaluation labels, not independent human gold truth. Use a
separately configured Ragas judge model where possible to reduce direct model
reuse, but do not treat model diversity as proof of independent correctness.

For unsupported questions, evaluate the system's abstention decision and
abstention reason separately. Do not treat an empty response or a generic
"not found" string as a normal reference answer for context recall or answer
correctness.

## Metric plan

| Metric | Required signal | Current data readiness |
|---|---|---|
| Faithfulness | Response and exact retrieved contexts | Implemented for completed answer records; abstentions are excluded |
| Answer relevancy | User question and response | Implemented; one answered sample passed a live smoke evaluation |
| Context precision | Retrieved contexts and reference answer | AI-reviewed references available; diagnostic only |
| Context recall | Retrieved contexts and reference answer | AI-reviewed references available; diagnostic only |
| Answer correctness | Response and reference answer | AI-reviewed references available; diagnostic only |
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
| 16.4 | Context precision and recall | Implementation complete; accepts complete AI-reviewed Golden references and reports their provenance |
| 16.5 | Answer relevancy and correctness | Implementation complete; live relevancy smoke passed; correctness accepts AI-reviewed Golden references |
| 16.6 | Reporting | Complete — unified JSON/Markdown report with metric-specific coverage, per-case status, provenance checks, and reference-review blockers |
| 16.7 | Regression tests | Complete — 72 evaluation tests and 535 project tests pass with provider credentials unset; 6 expected project skips |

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

## Task 16.4 — Context Precision and Context Recall

**Status: implementation complete; reference-answer review pending.**

Ragas v0.4.4 `ContextPrecision.ascore` and `ContextRecall.ascore` both require a
question, a reference answer, and retrieved context strings. The v4 qrel dataset
contains exact evidence spans and relevance grades, not canonical natural-
language answers. These qrels cannot be passed as natural-language references,
and a judge model must not write an answer key that it then grades itself.

`experiments/evaluation/ragas/context_metrics.py` accepts either the legacy
Ragas reference file or the canonical KnowledgePilot Golden Dataset. The
preferred path uses the reviewed Golden Dataset loader and maps AI-reviewed or
legacy human-approved answerable cases to Ragas references. It preserves the
reviewed expected answerability and evidence spans rather than forcing the
proposed source qrels to remain unchanged. The original proposed labels,
evidence and source SHA-256 remain in the Golden Dataset for audit. AI-review
provenance, including the model, prompt, source-template hash and non-blind
execution note where applicable, is carried into the Ragas report.

The legacy Ragas-only reference template remains available for backwards
compatibility and still requires its legacy human-attestation fields. For new
runs, use the AI-only Golden reviewer described in `docs/learning-notes/module-04.md`.
It covers all 32 test questions, preserves the proposed labels, writes canonical
answers for supported questions, and keeps low-confidence or invalid cases
pending. Once the AI reviewer and Golden loader accept the complete dataset,
pass it to Ragas with `--golden-dataset`. Its provenance remains explicitly
AI-generated, not independent human gold truth.

```bash
.venv-eval/bin/python -m experiments.evaluation.ragas.prepare_reference_answers
```

The legacy template intentionally does **not** create reference-answer text.
It remains accepted by `--reference-answers`, but requires the source qrels to
remain unchanged and should not be used when a reviewer corrects a source label
or evidence span. The Golden Dataset path supports those corrections while
preserving the source-proposed labels and evidence for audit.

The v4 PostgreSQL source is DocBook SGML. Its four qrel spans are extracted from
the same `title`/`para`/`programlisting`/`synopsis` block-text transformation
used by the retrieval benchmark; they are not expected to be literal substrings
of the raw SGML file. Review them against the rendered/extracted document
content, not by searching the raw markup for a single verbatim line.

The retrieval-only `experiments/retrieval/run_retrieval_evaluation.py` benchmark
supports `--context-metrics-inputs-jsonl`. It exports the exact top-10 hybrid-RRF
passage texts, IDs, ranks, source paths, and page numbers for every question in
the untouched `test` split, including unanswerable queries. The source-holdout
assignments were checked: fold A holds out the dataset's test sources, while
fold B holds out calibration sources. Therefore the test metric export uses
fold A only; mixing fold B would mix calibration questions into the test
reference set. The export is tied to the dataset hash, test query manifest,
fold ID, embedding model, chunking settings, retriever and top-k, and is kept in
the git-ignored `runs/` directory. Unlike the generation evaluator's optional
context sidecar (used only for a small integration smoke test), this retrieval-
only export is the complete input for Context Precision/Recall.

Run the full retrieval-only test export (the benchmark does not call Groq):

```bash
.venv/bin/python -m experiments.retrieval.run_retrieval_evaluation \
  --dataset experiments/retrieval/evaluation_dataset_v4.json \
  --report experiments/evaluation/ragas/runs/context_retrieval_benchmark.md \
  --json experiments/evaluation/ragas/runs/context_retrieval_benchmark.json \
  --context-metrics-inputs-jsonl experiments/evaluation/ragas/runs/context_retrievals_v4_test.jsonl
```

After the Golden AI reviewer has produced a complete dataset and the
reviewed-dataset loader accepts it, run:

```bash
.venv-eval/bin/python -m experiments.evaluation.ragas.run_context_metrics \
  --golden-dataset experiments/evaluation/golden/ai_reviewed/golden_rag_quality_v1.test.ai_reviewed.jsonl \
  --retrieved-contexts experiments/evaluation/ragas/runs/context_retrievals_v4_test.jsonl
```

The scorer reports Context Precision and Context Recall separately, including
coverage gaps, provider errors, invalid scores, and queries with no retrieved
contexts. An empty retrieval set is reported as `no_retrieved_context`, not an
invented zero. Only the untouched `test` split is accepted by the scoring CLI.
The resulting Context Precision/Recall scores are diagnostics against
AI-generated references. They must be reported with the Golden model/prompt
provenance and must not be described as independent human-grounded quality
estimates or used to configure the production evidence gate.


## Task 16.5 — Answer Relevancy and Answer Correctness

**Status: implementation complete; Answer Correctness review gate pending.**

`experiments/evaluation/ragas/answer_metrics.py` defines a versioned input
contract for completed answers. The existing answer benchmark now accepts
`--answer-metrics-inputs-jsonl` and exports the question plus newline-separated
verified claims, dataset SHA-256/version, fold, answer/verifier model IDs, and
embedding model. Only completed `answered` records are exported; abstentions
and pipeline errors remain separate operational/answerability outcomes.
Checkpoint and sidecar IDs must match, so a resumed run cannot silently mix or
omit answer records. Use a new output path with each `--fresh` benchmark run.

Ragas `AnswerRelevancy` requires an embedding component as well as the judge
LLM. To keep the evaluation environment isolated without duplicating the
large PyTorch/Sentence Transformers stack, `ProjectBgeEmbeddings` subclasses
Ragas' embedding interface and communicates with a persistent local worker
started under the project's existing `.venv`. The worker loads the cached
`BAAI/bge-small-en-v1.5` snapshot directly, applies the same BGE query
instruction and normalization as KnowledgePilot retrieval, and runs in offline
Hugging Face mode. Ragas therefore uses the same 384-dimensional embedding
model as the retriever without adding Torch or Sentence Transformers to
`.venv-eval` or production dependencies. The worker is closed after each run.

`run_answer_metrics.py` always runs Answer Relevancy on completed answer rows.
Answer Correctness uses Ragas' factuality classification plus BGE semantic
similarity (`weights=[0.75, 0.25]`) against the reviewed reference-answer set
from Task 16.4. If no reference file is provided, the report explicitly marks
Answer Correctness as `blocked_missing_approved_references`; it does not score
an empty or synthetic reference. When the AI-reviewed Golden file is supplied,
the loader validates the complete reviewed test split, its model/prompt
provenance and the exact source dataset hash before initializing the BGE worker
or Groq judge. The resulting score is model-assisted and not independently
validated against human gold truth.

Capture answer inputs using the generation benchmark (source-text and answer
sidecars are git-ignored):

```bash
set -a && . ./.env && set +a
.venv/bin/python -m experiments.generation.run_answer_evaluation \
  --fold-id fold_a --max-queries 4 --fresh \
  --output-json experiments/evaluation/ragas/runs/answer_metrics_generation.json \
  --output-md experiments/evaluation/ragas/runs/answer_metrics_generation.md \
  --checkpoint-json experiments/evaluation/ragas/runs/answer_metrics_generation.checkpoint.json \
  --answer-metrics-inputs-jsonl experiments/evaluation/ragas/runs/answer_metrics_inputs.jsonl
```

Run Answer Relevancy and inspect the explicit Answer Correctness gate:

```bash
.venv-eval/bin/python -m experiments.evaluation.ragas.run_answer_metrics \
  --inputs experiments/evaluation/ragas/runs/answer_metrics_inputs.jsonl \
  --output experiments/evaluation/ragas/runs/answer_metrics_scores.json
```

After the Golden AI reviewer has generated a complete dataset accepted by the
Golden loader, add
`--golden-dataset experiments/evaluation/golden/ai_reviewed/golden_rag_quality_v1.test.ai_reviewed.jsonl`
to enable Answer Correctness. The report contains per-case scores, coverage,
judge and embedding model IDs, errors, and the AI-review provenance.

### Live Answer Relevancy smoke result

The existing Q072 answer from the prior Faithfulness pilot was reused, so this
check did not regenerate the answer. With Groq judge `qwen/qwen3.8-27b`, BGE
`BAAI/bge-small-en-v1.5` (384 dimensions), and `strictness=1`, Ragas Answer
Relevancy returned **0.9501638626** for the single sample. The run completed
with no judge or embedding error. The report correctly marked Answer
Correctness as blocked because no AI-reviewed Golden Dataset was supplied. This is a
one-sample integration result only, not a representative quality estimate or
an independent correctness judgment. Use the default `strictness=3` for
normal evaluation runs; strictness 1 was used only to minimize calls in this
smoke check.

## Task 16.6 — Unified evaluation reporting

**Status: implementation complete.**

`experiments/evaluation/ragas/unified_report.py` combines the existing
Faithfulness, Context Precision/Recall, and Answer Relevancy/Correctness JSON
reports into one versioned JSON file and a readable Markdown report. It does
not call Ragas, Groq, or the embedding worker; report generation is a local,
deterministic post-processing step.

The report preserves five independent metric sections and their own sample
denominators. For each metric it records status, mean where valid, attempted
samples, scored samples, score coverage, provider errors, invalid scores,
no-retrieved-context cases, and per-case IDs/statuses/scores. A missing report
is `not_provided`; Answer Correctness retains
`blocked_missing_approved_references` until the review gate is satisfied.
Missing, failed, invalid, blocked, and no-context cases are never converted to
zero. The report deliberately does not calculate a cross-metric overall RAG
score because the metrics measure different properties and their denominators
are not interchangeable.

Dataset SHA-256 and version must agree across supplied metric reports. The
report also records fold IDs by source report, source report timestamps,
provider/judge model IDs, and the embedding model. Before rendering, it checks
that per-case result counts and status counts match each metric summary, IDs
are unique, scores are finite-range values, and aggregate means match the
scored case rows. The Markdown output includes a metric summary table, dataset
provenance, context test-set retrieval coverage when available, and per-case
tables. It does not copy source passages, generated answers, API credentials,
or raw provider payloads into the unified report.

Generate the unified report from any completed metric reports. Until reference
review is complete, omit `--context-report`; the resulting report will mark
Context Precision/Recall as `not_provided` and Answer Correctness remains
`blocked_missing_approved_references`:

```bash
.venv-eval/bin/python -m experiments.evaluation.ragas.unified_report \\
  --faithfulness-report experiments/evaluation/ragas/runs/faithfulness_pilot_scores.json \\
  --answer-report experiments/evaluation/ragas/runs/answer_metrics_pilot_scores.json \\
  --output-json experiments/evaluation/ragas/runs/unified_evaluation_report.json \\
  --output-md experiments/evaluation/ragas/runs/unified_evaluation_report.md
```

After Context Precision/Recall has been scored against the approved 16-row
reference-answer set, add:
`--context-report experiments/evaluation/ragas/runs/context_metrics_scores.json`.
The report builder rejects mixed dataset snapshots rather than presenting
incomparable metrics as one evaluation run.

### Pilot unified report

The first local report combines the existing Q072 pilot outputs: Faithfulness
**1.0000 (1/1)** and Answer Relevancy **0.9502 (1/1)**. Context Precision and
Context Recall are marked `not_provided`; Answer Correctness is marked
`blocked_missing_approved_references`. These are smoke-test outputs for one
answered query, not representative quality estimates. The source JSON and
Markdown report files are written under the git-ignored `runs/` directory.

## Task 16.7 — Regression and offline-safety tests

**Status: complete.**

The default test path is offline. The Groq adapter tests use `httpx.MockTransport`
and a test-only API key; the metric runners inject fake judges and fake Ragas
metrics; the BGE worker tests launch a local fake Python process. No evaluation
unit test sends a request to Groq, Hugging Face, or another external service.
Live smoke checks remain explicit manual commands and are not run by pytest.

Run the isolated Ragas test suite without provider credentials:

```bash
env -u GROQ_API_KEY -u HF_TOKEN -u RAGAS_GROQ_MODEL -u GROQ_VERIFIER_MODEL -u GROQ_MODEL \\
  .venv-eval/bin/python -m pytest -q tests/unit/evaluation
```

Run the full project suite in the production environment, also without
provider credentials:

```bash
env -u GROQ_API_KEY -u HF_TOKEN -u RAGAS_GROQ_MODEL -u GROQ_VERIFIER_MODEL -u GROQ_MODEL \\
  .venv/bin/python -m pytest -q
```

Verified results: 72 passed in the evaluation suite and 535 passed, 6 skipped
in the full project suite. The skips are existing optional project tests; no
Ragas evaluation test is skipped in `.venv-eval`. Ruff, compilation, and
`pip check` also pass. The production `.venv` still does not contain Ragas,
OpenAI, or LangChain; `.venv-eval` remains pinned by the 95-package evaluation
lock.

## Production safety gate

No Ragas metric or aggregate from the current small/provisional corpus may
configure the production evidence gate. Keep the current fail-closed runtime
behavior until a larger untouched document-level holdout, independent review,
and threshold-risk analysis demonstrate acceptable false-acceptance risk.