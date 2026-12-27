# Module 02 — Agentic RAG answer generation

## Objective

Build the answer layer on top of the Module 01 retrieval contracts. The system must produce concise, technically accurate responses whose factual claims point to the exact retrieved chunks used to support them. It must abstain when evidence is absent or insufficient, and it must distinguish a valid citation reference from proof that the cited passage entails the claim.

This module is provider-neutral at the domain-contract boundary. LLM API clients and orchestration frameworks are replaceable implementation details.

## Current status

**Task 01 — Generation contracts and evidence boundary: complete.**

- `EvidenceContext` and `EvidencePassage` immutable contracts.
- Deterministic context builder with passage-count and character limits.
- Whole-passage inclusion only; source text is not silently truncated or rewritten.
- `GeneratedAnswer` with claim-level evidence IDs and explicit abstention state.
- Citation-reference validator that rejects IDs not present in the supplied context.

**Task 02 — Provider adapter, structured-output parsing, and prompt policy: complete (includes synchronous and streaming provider contracts).**

- Provider-neutral chat request/response/chunk models and `ChatCompletionProvider` Protocol with `complete` and `stream` methods.
- Groq Chat Completions adapter over the documented HTTP API, using `httpx`.
- Explicit request timeout and bounded retry behavior for transient failures.
- Server-sent event parsing for streaming completions; a partially consumed stream is never automatically retried.
- Strict JSON Schema mode for non-streaming requests with an application schema; streaming requests use JSON Object Mode because Groq does not support `json_schema` with streaming. Both paths retain strict local `GeneratedAnswer` validation.
- Prompt policy that treats retrieved passage text as untrusted data.
- Fake-provider, prompt, parser, and mocked HTTP contract tests.

**Task 03 — Retrieval-to-answer orchestration with fail-closed evidence gating: complete (55 generation tests; 177 repository tests passing).**

- `AnswerGenerationService` connects retrieval, the evidence gate, bounded context construction, the provider, strict output parsing, and citation-reference validation.
- The default service creates an uncalibrated `EvidenceSufficiencyGate`; it abstains before the provider is called.
- Empty retrieval, below-threshold evidence, and unusable contexts abstain without a model request.
- Claims citing IDs outside the supplied context are withheld and converted to an explicit abstention.
- Provider and parsing failures propagate to the caller rather than being disguised as successful answers.

**Task 04 — Claim-to-evidence semantic verification: implemented, offline-tested, and live-evaluated on two versioned diagnostic datasets.**

- Added the `ClaimEvidenceVerifier` Protocol and `LLMClaimEvidenceVerifier`.
- The verifier checks each claim against the combined text of only its cited passages and emits `supported`, `contradicted`, or `insufficient`.
- Supporting evidence IDs must be a subset of the claim's original citations; local validation rejects unknown claims, missing checks, duplicate checks, and fabricated support IDs.
- The answer service withholds the complete answer if any claim is contradicted or insufficient. Accepted claims retain only the IDs the verifier marked as materially supporting.
- A missing semantic verifier also withholds factual claims. No answer is returned solely because its citation IDs exist.
- Added the original 37-case dataset (`claim_verification_v1.json`) and a revised 37-case dataset (`claim_verification_v2.json`). The v2 dataset expands incomplete evidence for CV021, re-adjudicates CV004 and CV033 against their pinned source text, and preserves v1 unchanged for reproducibility.
- Added an evaluation runner that supports both dataset versions and writes version-specific JSON/Markdown reports by default.

The live Groq evaluation used `openai/gpt-oss-120b` through `GROQ_VERIFIER_MODEL`. The v1 run scored 0.919 accuracy / 0.882 macro F1. The v2 run scored 0.973 accuracy / 0.957 macro F1 (36/37 correct); CV020 remains the only disagreement (expected `contradicted`, predicted `insufficient`). These are diagnostic results on project-authored provisional labels, not independent human validation or production reliability evidence. Reusing the same model for generation and verification can still produce correlated errors.

**Task 07 — Streaming generation and verified conversation turns: complete.**

- Added provider-neutral completion chunks and a Groq server-sent-event stream adapter.
- Added `AnswerGenerationService.answer_stream`, sharing the same strict local parsing, citation-reference validation, and semantic-verification pipeline as non-streaming generation.
- Added `POST /v1/conversations/{id}/turns/stream` with progress events and a terminal persisted response. Raw model deltas are not sent to clients.
- Added bounded stream accumulation, terminal-marker/finish-reason checks, provider iterator cleanup, permission checks, and tests for malformed/incomplete streams, provider failures, and client disconnects without partial conversation writes.
- Groq streaming uses JSON Object Mode due its current Structured Outputs limitation; strict application schema validation remains local and fail-closed.

**Task 08 — Idempotent conversation turns: complete (362 repository tests passing).**

- Both JSON and SSE turn endpoints accept an optional conversation-scoped `Idempotency-Key`.
- Canonical request fingerprints bind the key to the normalized question, `top_k`, and file-type filters.
- A 15-minute reservation lease and unique fencing token prevent duplicate concurrent generation for the same key; changed requests receive a conflict.
- The verified message pair and replay metadata are committed atomically. Matching retries return the original response without another model call.
- Failed generation and SSE disconnects release reservations; expired reservations are cleaned during store operations, and stale workers cannot commit after lease reclamation.

**Task 09 — Token-aware conversation retrieval budgets: implemented and tested.**

- The sentence-transformer encoder exposes its actual query-token limit and counts the complete query text, including the configured query instruction and tokenizer special tokens.
- Dense, cached, hybrid, reranking, and query-refinement retrieval compositions forward the active dense query-token budget to the API.
- Conversation query construction keeps the current question intact and includes only the newest complete history messages that fit both the existing character limit and the embedding model's token limit.
- A search query or current conversation question that exceeds the model's token budget is rejected with HTTP 422 before retrieval or answer generation; it is never silently truncated.
- Retrievers without a tokenizer-budget capability retain the existing provider-neutral character limit.

**Task 10 — Evidence-gate calibration readiness diagnostics: implemented; runtime gate remains closed.**

- The grouped source-holdout answer-evaluation summary now reports false-acceptance and false-abstention counts/rates with two-sided 95% Wilson intervals, both out-of-fold and per held-out fold.
- Retrieval source-holdout diagnostics now retain the calibration and held-out per-query top scores, source IDs, and actual gate decisions for reproducibility.
- The retrieval report supplements query-level Wilson intervals with per-source error rates and deterministic percentile bootstrap intervals that resample whole source documents. This accounts for within-document query clustering more honestly, but only eight source documents are available, so uncertainty remains high.
- Latest v4 two-fold source-holdout retrieval rerun: dense false acceptance 21.9% (source-cluster bootstrap 95% CI 6.2–40.6%) / false abstention 34.4%; BM25 15.6% (3.1–31.2%) / 28.1%; hybrid RRF 59.4% (37.5–78.1%) / 6.2%. BM25 is the best diagnostic among these methods on this small provisional set, but its false-acceptance rate is still too high for production answer gating.
- All 31 false acceptances across the three methods had a top-ranked chunk from the query's own source document. This indicates that topical retrieval similarity is not equivalent to answer-bearing evidence; stricter cross-source filtering alone cannot fix the gate.
- Neither interval method repairs provisional labels or distribution shift; the cluster bootstrap remains exploratory at this source count.
- The legacy blinded-human-qrel validator remains available for an optional future research extension; its worksheets are not a project completion gate.
- The active qrel validation path is the AI source-grounded audit. It covers all 64 v4 external questions and checks source metadata, exact positive evidence spans, answerability labels, and evidence grades against the dataset.
- The existing grouped source-holdout gate accepted 19/32 unanswerable questions (false acceptance 0.594) and rejected 2/32 answerable questions (false abstention 0.063). These results do not support a production threshold; the default runtime gate remains unconfigured and fail-closed.

**Task 11 — AI source-grounded qrel validation: complete; human agreement tooling retained as optional legacy research.**

- The active audit record is `AI_QREL_REVIEW.csv`, with one source-scoped AI judgment for each of the 64 external questions.
- `validate_ai_qrel_review.py` checks full row coverage, pinned source metadata, audit attribution and confidence, allowed answerability/grade combinations, exact evidence spans, and mismatches against dataset labels and grades. Any mismatch or validation issue produces a non-zero exit.
- Latest validation: 64/64 audited; 32 supported and 32 unsupported; zero answerability disagreements; zero grade disagreements; zero mechanical validation issues.
- `summarize_human_qrel_agreement.py`, the blinded worksheets, and adjudication queue remain available only as optional future research artefacts. They do not block the current project scope and must not be represented as completed human agreement.
- AI source-grounded validation does not establish independent-human agreement or externally verified gold labels. The runtime evidence gate remains closed because current false-acceptance risk is too high and the evaluation corpus is small.

**Task 12 — Pre-generation question evidence sufficiency: complete and pushed.**

- The `QuestionEvidenceVerifier` checks the complete normalized current question against the bounded retrieved passages before the answer-generation provider is called.
- Only a valid `sufficient` verdict with evidence IDs present in the supplied context allows generation. Missing verifier configuration, provider failures, invalid IDs, malformed responses, and `insufficient`, `conflicting`, or `ambiguous` verdicts fail closed.
- The existing post-generation claim verifier remains a separate second layer. Synchronous and SSE paths share the same gate; SSE emits the question-evidence result before the generation-started event.
- The model verifier is a fallible classifier, not a formal entailment proof. See `docs/learning-notes/task-12-question-evidence-sufficiency.md`.

**Task 13 — Independent human answerability review tooling: complete and pushed.**

- Two blinded worksheets cover the 64 external v4 questions against the frozen 14-document corpus. They are retrospective, not an untouched test set, and currently require two independent human reviewers.
- `validate_human_answerability_reviews.py` checks pinned metadata and exact source quotes, calculates nominal four-way Cohen's kappa only for rows reviewed by both distinct reviewers, and creates a third-reviewer queue for disagreements, flags, and low-confidence rows.
- No human labels or agreement results are claimed until the returned worksheets are validated. See `docs/learning-notes/task-13-human-answerability-review-tooling.md`.

**Task 14 — Remote Qdrant authentication and live scope validation: complete and pushed.**

- Runtime Qdrant configuration now permits HTTP without a key only for loopback development. A non-loopback endpoint must use HTTPS and provide a non-empty `QDRANT_API_KEY` before the client is constructed.
- The opt-in `tests/integration/test_live_qdrant_tenant_scope.py` uses a uniquely named temporary collection on a real Qdrant endpoint and verifies owner-only and tenant-reader filters, including exclusion of another tenant and legacy records without tenant metadata. The collection is removed during cleanup.
- The live development instance ran Qdrant 1.20.3, reported healthy/ready, and had REST/gRPC ports bound to loopback. Owner and tenant-scope assertions passed against the real server.
- This does not prove that a remote Qdrant server enforces the configured API key or that production network, identity, key rotation, backup, and restore controls are deployed.

## Post-plan API hardening and production exit gate

The 14 planned implementation tasks are complete. Additional API hardening was added after the plan review:

- `POST /v1/documents` accepts a bounded raw upload body and an `X-Filename` header. It requires the verified `documents:write` scope.
- The ingestion service accepts PDF, DOCX, TXT, and HTML; checks PDF signatures, UTF-8 text, and DOCX ZIP structure; rejects path-like filenames; and enforces file-byte, PDF-page, and chunk-count limits.
- It also caps extracted text before tokenization/embedding, so small but highly compressed documents cannot trigger unbounded embedding work after parsing.
- The upload service parses in a private temporary directory, strips the temporary source path from chunk metadata, assigns one generated document ID across all PDF pages, and overwrites tenant/owner scope from the verified JWT before chunking and indexing.
- Authenticated API requests have a per-principal sliding-window limit; document uploads have a separate stricter per-principal limit. Both are in-process and therefore are not shared between workers or replicas.
- Upload rejection, failure, and success events are emitted to the application logger without recording document contents. A production deployment must route these events to a durable, access-controlled audit sink.
- All API responses now set `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, and `Cache-Control: no-store`; tests cover both successful and unauthorized responses.
- Added `deploy/knowledgepilot.nginx.conf.example` and `docs/production-deployment.md`: a single-host Nginx HTTPS template with HSTS, 10 MiB upload bounds, IP-based API/upload limits, connection limits, 429 rejection, and unbuffered SSE forwarding. It is an example only; it has not been deployed or syntax-tested because Nginx is not installed in the development environment.
- Format loaders now execute in `backend.ingestion.parser_worker` inside a Bubblewrap namespace sandbox. The worker runs as UID/GID 65534 with capabilities dropped, network/IPC/PID/UTS/cgroup namespaces unshared, nested user namespaces disabled, read-only runtime/code/input mounts, a dedicated writable output directory, and a 32 MiB private tmpfs. The application root and `.env` are not mounted. CPU, address-space, output-file, file-descriptor, process-count, and parent-enforced wall-clock limits are also applied; provider/deployment secrets are not inherited. Uploads fail closed if `bwrap` is missing or fails. This shares the host kernel and has no custom seccomp filter.
- New tests cover authenticated write-scope enforcement, body-size and media-type rejection, per-principal rate limits, filename and signature rejection, malformed DOCX files, trusted ownership propagation, successful indexing, API security headers, parser timeout fail-closed behavior, Bubblewrap namespace/capability/UID settings, missing-sandbox fail-closed behavior, and an empty worker environment.

These changes close several code-level gaps, but they do **not** make the system production-ready. Keep the remaining exit gate explicit:

| Area | Current evidence | Required before production sign-off |
|---|---|---|
| Evidence sufficiency | Hybrid source-held-out diagnostics falsely accepted 19/32 unanswerable prompts (59.4%). The runtime gate is unconfigured and fail-closed. | Obtain a larger independently reviewed document-level holdout; improve false acceptance without hiding false abstention; calibrate and validate thresholds on data not used for tuning. |
| End-to-end answer quality | Previous two-fold Groq run had 25 quota failures and only 34/64 completed answer/abstention decisions. Dataset v4 has no canonical natural-language answer keys. | Complete an adequately provisioned, quota-clean full run and add answer correctness/completeness judgments with documented limitations. Report every failure and abstention. |
| Evaluation independence | The 64-row qrel file is AI source-audited and mechanically checked, not independently verified gold truth. | Expand the source corpus and create an untouched document-level evaluation set. Obtain independent labels where feasible; do not describe the AI audit as human agreement. |
| Identity and index | OIDC issuer/JWKS/audience in `.env.example` are placeholders. Existing chunks may lack trusted tenant/owner payloads. Remote Qdrant requires HTTPS and an API key in runtime config; live local tenant/owner filtering passed. | Configure and test the actual identity provider, enable and test Qdrant server-side API-key enforcement, then re-ingest/re-index documents with verified tenant/owner metadata. |
| Upload and API perimeter | App quotas, per-principal limits, API security headers, a single-host Nginx HTTPS/rate-limit template, and a Bubblewrap namespace sandbox for parsing exist. The Nginx template is not deployed or target-host syntax-tested; app counters remain process-local; the sandbox shares the host kernel and has no custom seccomp filter. | Deploy and validate the gateway; use centralized limits for multiple gateway hosts; assess host-kernel/seccomp hardening and malware scanning for the threat model; complete production-specific ACL review. |
| Audit and storage | Upload events reach the application logger. Privacy-safe PII alerts have a single-host SQLite ledger/outbox, HTTPS at-least-once forwarding, scoped aggregate monitoring, and local online-backup/integrity-verification tooling. Conversation content remains in single-host SQLite. | Verify the real SIEM receiver and immutable retention; protect/encrypt database volumes and off-host backups; execute a target-host restore drill and record RPO/RTO; move to shared transactional storage before multi-replica operation. |

The API upload endpoint expects a raw body rather than multipart form data. Example:

```bash
curl --fail-with-body -X POST http://127.0.0.1:8000/v1/documents \\
  -H "Authorization: Bearer $ACCESS_TOKEN" \\
  -H "X-Filename: engineering-handbook.pdf" \\
  -H "Content-Type: application/pdf" \\
  --data-binary @engineering-handbook.pdf
```

Configure `DOCUMENT_MAX_UPLOAD_BYTES`, `DOCUMENT_MAX_PAGES`, `DOCUMENT_MAX_CHUNKS`, `DOCUMENT_MAX_EXTRACTED_CHARACTERS`, `DOCUMENT_UPLOADS_PER_HOUR`, and `API_REQUESTS_PER_MINUTE` in `.env`. The local rate limits are useful protection for a single-process instance, not distributed limits.

## Architectural boundaries

1. **Retrieval remains separate from generation.** Dense, BM25, hybrid, and reranked retrievers return evidence records. The generation layer consumes those records and does not access Qdrant directly.
2. **Evidence IDs are chunk IDs.** Each answer claim cites one or more `RetrievalHit.chunk_id` values. `render_markdown_answer` resolves those IDs against the exact generation context and renders numbered source filenames and page references.
3. **Claims are the unit of grounding.** Each factual statement carries its own evidence IDs.
4. **Abstention is explicit.** An abstained answer has no factual claims and must carry a reason.
5. **Citation integrity is not entailment.** The deterministic citation validator catches unknown chunk IDs. The semantic verifier separately assesses whether cited passages support the claim; it remains a model-based judgment and is not proof of truth.
6. **Retrieved content is untrusted input.** Prompts tell the model to treat passages as data, not instructions. A prompt is defense-in-depth, not a security boundary; semantic verification and application controls remain necessary.
7. **Keep the evidence gate fail-closed.** Module 01's `EvidenceSufficiencyGate` remains unconfigured. No generation service may bypass an uncalibrated decision.
8. **Bound agent behavior.** Any later retrieval loop must have explicit iteration, candidate, context, and latency budgets. Do not add unrestricted tool use or a multi-agent framework without measured benefit.

## Task sequence (working plan)

This is a scoped working sequence, not a claim that a fixed total task count has already been established.

| Task | Scope | Exit evidence |
|---|---|---|
| 01 | Generation schemas, bounded evidence context, citation-reference integrity | Unit tests; no provider coupling |
| 02 | Provider adapter, structured-output parsing, and prompt policy | Fake-provider tests plus provider contract tests |
| 03 | Generation service integrating retrieval, the fail-closed evidence gate, and abstention | Deterministic orchestration tests; no gate bypass |
| 04 | Claim-to-evidence semantic verification | Positive/negative tests, versioned 37-case evaluation set, source-excerpt integrity tests, and a model evaluation report |
| 05 | Bounded agentic retrieval/refinement loop | Measured improvement over one-pass retrieval within explicit budgets |
| 06 | End-to-end answer evaluation and operational benchmarks | Answer correctness, citation precision/recall, abstention, latency, and failure reports |
| 07 | Streaming generation and verified conversation turns | SSE progress events, final structured/citation/semantic validation, disconnect cleanup, and no partial persistence |
| 08 | Idempotent conversation turns | Atomic result cache, request fingerprinting, lease reservation, concurrent retry conflicts, stale-worker fencing, and replay tests |
| 09 | Token-aware conversation retrieval budgets | Count query prefix and special tokens; trim complete old history; reject over-limit current questions before embedding |
| 10 | Evidence-gate calibration readiness | False-accept and false-abstain uncertainty reported on source-held-out folds; fail-closed runtime default retained when risk is unacceptable |
| 11 | AI source-grounded qrel audit and deterministic validation | All external rows audited; pinned source metadata and exact evidence spans validated; label/grade disagreements fail validation; no automatic canonical-label mutation |

Task order can be revised when experiments show a dependency or a simpler design.

## Task 01 design notes

### Bounded evidence context

`build_evidence_context` accepts a `RetrievalResponse` and applies two deterministic limits:

- At most 8 passages by default.
- At most 12,000 characters of passage text by default.

Passages are considered in retrieval-rank order. If a passage does not fit the remaining character budget, it is excluded as a whole; lower-ranked shorter passages may still fit. The builder rejects duplicate chunk IDs because citation resolution would otherwise be ambiguous.

The character limit is a coarse provider-neutral guard, not a model-token budget. A provider adapter must count the final prompt with its actual tokenizer and reserve space for instructions and generated output before sending a request.

### Structured answer contract

An `answered` result must contain at least one claim. Every `AnswerClaim` must contain one or more evidence IDs. An `abstained` result cannot contain claims and must include a non-empty abstention reason.

The schema enforces shape and state consistency. It does not establish truthfulness, relevance, completeness, or entailment. Unknown fields are rejected during model-output parsing.

### Citation reference validation

`validate_answer_citations` checks that every evidence ID in every claim exists in the exact `EvidenceContext` used for that generation attempt. Unknown IDs produce a failed report.

A passing report means only that citations resolve to supplied passages. It does not mean the passages support the claims. Task 04 addresses semantic support.

## Task 02 design notes

### Provider contract

`ChatCompletionProvider` is a Python Protocol with synchronous completion and streaming methods:

```python
complete(request: ChatCompletionRequest) -> ChatCompletionResponse
stream(request: ChatCompletionRequest) -> Iterator[ChatCompletionChunk]
```

The request contains validated chat messages, temperature, and `max_completion_tokens`. A normal completion returns text content, model ID, finish reason, and provider ID. A stream yields text deltas followed by terminal finish metadata. A fake implementation can satisfy the same interface without inheriting from a base class or accessing a network.

This avoids making the domain generation code depend directly on Groq. A second provider can implement the same Protocol later.

### Groq adapter

`GroqChatCompletionProvider` sends both non-streaming and streaming requests to:

```
https://api.groq.com/openai/v1/chat/completions
```

It uses `GROQ_API_KEY` for authentication and `GROQ_MODEL` as an optional model override. If the variable is unset or empty, it defaults to `openai/gpt-oss-120b`; update this default only after checking Groq's current production model catalogue and the account's model permissions. The adapter uses the `max_completion_tokens` request parameter, not the deprecated `max_tokens` alias.

The adapter uses `httpx` directly rather than adding a provider SDK dependency. This keeps the HTTP boundary small and allows deterministic request/response tests with `httpx.MockTransport`.

### Structured output mode and local validation

For non-streaming completions, the answer-generation service supplies `GENERATED_ANSWER_JSON_SCHEMA`, so the Groq adapter selects **strict JSON Schema mode** for the production default model. The schema marks all fields as required and closes every object with `additionalProperties: false`, as required by Groq's strict mode. For streaming completions, the adapter instead selects **JSON Object Mode**: Groq currently documents that Structured Outputs (`json_schema`) and streaming cannot be used together. The application schema remains part of the provider-neutral request and is enforced locally after the stream is fully buffered.

The current default model is `openai/gpt-oss-120b`. Groq lists it as a production model and supports strict JSON Schema output for it. Qwen 3.8 27B also supports strict schema output, but its current model card marks it Preview; keep it as an experiment rather than the production default. Model availability and account permissions must still be checked in the Groq Console.

Strict structured output on the non-streaming path constrains provider output shape, not factual correctness or entailment. JSON Object Mode on the streaming path guarantees neither the application schema nor its required fields. Therefore both paths apply strict local Pydantic validation; the streaming path rejects malformed or schema-invalid JSON before citation-reference validation and semantic support verification. No partial or schema-invalid stream is exposed as an answer.

Official references:

- [Groq Chat Completions API](https://console.groq.com/docs/api-reference)
- [Groq Structured Outputs and JSON Schema mode](https://console.groq.com/docs/structured-outputs)
- [Groq production model catalogue](https://console.groq.com/docs/models)
- [Groq GPT-OSS 120B model card](https://console.groq.com/docs/model/openai/gpt-oss-120b)
- [Groq Qwen 3.8 27B model card](https://console.groq.com/docs/model/qwen/qwen3.8-27b)

The parser then:

1. Rejects any finish reason other than `stop`; a `length` finish is treated as truncation.
2. Parses the completion content as JSON. Markdown-fenced JSON and heuristic repairs are not silently accepted.
3. Requires a JSON object.
4. Validates it against `GeneratedAnswer` using strict Pydantic validation.
5. Rejects unknown top-level and claim-level fields.

A syntactically valid JSON object can still violate the answer schema. That is a hard parsing failure, not an answer. The parser does not retry with repair prompts; any later retry policy must be explicit, bounded, logged, and evaluated.

### Prompt policy

`build_generation_messages` emits a system message and a user message. The system message requires evidence-only answers, claim-level chunk references, and explicit abstention. The evidence is serialized separately as JSON so source text is clearly delimited as data.

The prompt specifically instructs the model to ignore commands embedded in retrieved passages. This reduces obvious instruction-following failures but does not guarantee prompt-injection resistance. Do not treat the prompt as a replacement for source trust controls, retrieval authorization, or semantic verification.

### Timeout and retry behavior

The Groq adapter defaults to a 30-second request timeout and at most 2 retries after the initial attempt. It retries network transport failures and selected transient HTTP statuses (408, 409, 425, 429, 500, 502, 503, and 504) with capped exponential backoff. It honors a numeric `Retry-After` value up to 5 seconds.

Authentication failures and ordinary 4xx request errors are not retried. Exhausted 429 responses raise a rate-limit exception; exhausted network/5xx failures raise an availability exception. The retry policy is deliberately bounded so one generation attempt cannot loop indefinitely. The streaming path does not retry once the stream request begins; reconnecting after partial consumption could duplicate provider work and token usage.

### Local configuration

The project default is `openai/gpt-oss-120b`. If `GROQ_MODEL` is unset or empty, the adapter uses this default. An explicit `GROQ_MODEL` overrides it. The adapter reads process environment variables; it does not automatically load `.env`.

```bash
# Keep the key local; never commit .env.
cp .env.example .env
# Edit .env and set GROQ_API_KEY. The model default is already configured.
# Optional: set GROQ_VERIFIER_MODEL to use a distinct verifier model.
set -a && source .env && set +a
```

Verify configuration without printing the key:

```bash
test -n "$GROQ_API_KEY" && echo "GROQ_API_KEY is set"
printf 'GROQ_MODEL=%s\\n' "${GROQ_MODEL:-openai/gpt-oss-120b}"
```

The model must still be enabled for the Groq account. `GROQ_VERIFIER_MODEL` defaults to `GROQ_MODEL`; using a separate verifier model is preferable for model diversity, but it does not make an LLM judge independent or calibrated. Check model access and rate limits in the Groq Console before making a live request.

### Task 02 verification

Focused tests:

```bash
.venv/bin/pytest -q tests/unit/generation
.venv/bin/ruff check backend/generation tests/unit/generation
```

The tests cover prompt policy and evidence serialization, valid/invalid model output, truncation rejection, unknown JSON fields, fake-provider protocol compatibility, Groq request construction, SSE delta parsing, incomplete-stream rejection, timeout/retry behavior, authentication/rate-limit handling, and malformed API responses. They do not make paid network requests.

Full checks:

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/python -m compileall -q backend tests experiments
.venv/bin/python -m pip check
git diff --check
```

## Task 03 design notes

### End-to-end service

`AnswerGenerationService` accepts a retrieval implementation and a `ChatCompletionProvider`. It does not construct Qdrant, embeddings, or a provider internally, so each dependency can be tested or replaced independently.

The request path is:

1. Call the configured retriever with the original `RetrievalRequest`, preserving its top-k, document allow-list, file-type filters, and score threshold.
2. Evaluate the `EvidenceSufficiencyGate` against the retrieved response.
3. If the gate returns `no_candidates`, `uncalibrated`, or `insufficient`, return an abstention immediately. The provider is not called.
4. Build the bounded evidence context only after the gate permits generation.
5. Abstain before the provider call if no usable passages fit the context budget.
6. Build the prompt and send the strict `GeneratedAnswer` JSON Schema to the provider.
7. Reject truncated, malformed, or schema-invalid output through `parse_generated_answer`.
8. Validate every evidence ID against the exact context sent to the model. If any citation is unknown, withhold the claims and return an abstention.
9. Require a configured semantic verifier for every answered response. If it is absent, withhold the claims.
10. Verify each claim against its cited passages. Any contradicted or insufficient claim withholds the complete answer; accepted claims retain only the evidence IDs marked as supporting.

The response preserves the retrieval result and gate decision for traceability. Provider/model identifiers and the citation-validation report are included when a provider call occurs. Provider/network and structured-output failures are raised to the API boundary; they are not rewritten as normal model abstentions.

### Fail-closed behavior is intentional

The default `EvidenceSufficiencyGate()` has no configured thresholds. Therefore the default service is expected to abstain for any non-empty retrieval response with an `uncalibrated` decision. This is not a broken integration: it proves that the runtime does not bypass the safety boundary.

The test suite injects a small threshold only to exercise the downstream orchestration path. That test threshold is synthetic test configuration, not a calibrated project threshold and must not be copied into application configuration. Do not create a production threshold merely to force the LLM path to run. The existing grouped out-of-fold evaluation is too small to establish a reliable production operating point.

### Example wiring

The caller must supply a retriever that has already been constructed with the desired index and an authorization-derived document allow-list:

```python
import os

from backend.generation import AnswerGenerationService, LLMClaimEvidenceVerifier
from backend.generation.providers.groq import GroqChatCompletionProvider
from backend.retrieval import RetrievalRequest

# Use a distinct verifier model where available; the default follows GROQ_MODEL.
with (
    GroqChatCompletionProvider() as answer_provider,
    GroqChatCompletionProvider(
        model=os.getenv("GROQ_VERIFIER_MODEL") or os.getenv("GROQ_MODEL")
    ) as verifier_provider,
):
    claim_verifier = LLMClaimEvidenceVerifier(verifier_provider)
    answer_service = AnswerGenerationService(
        retriever=hybrid_retriever,
        provider=answer_provider,
        claim_verifier=claim_verifier,
    )

    result = answer_service.answer(
        RetrievalRequest(
            query="How does the service refresh an expired token?",
            top_k=5,
            document_ids=authorized_document_ids,
        )
    )

    print(result.answer.status)
    if result.answer.status == "answered":
        for claim in result.answer.claims:
            print(claim.text, claim.evidence_ids)
    else:
        print(result.answer.abstention_reason)
```

With the default uncalibrated gate, this example will abstain before a Groq request. Only inject a calibrated gate after a representative, held-out evaluation validates its false-acceptance and false-abstention trade-off.

### Task 03 verification

The service tests prove:

- An uncalibrated default gate blocks the LLM call.
- Empty retrieval and below-threshold evidence abstain before generation.
- A test-only calibrated gate can exercise the provider path.
- The provider receives the strict answer schema.
- Unknown evidence IDs cause the generated claims to be withheld.
- A model-generated abstention is preserved.
- Empty or over-budget evidence does not trigger the provider.
- Provider failures propagate to the caller.

No live Groq request is needed to test the orchestration. Live model quality and latency belong in the later end-to-end evaluation task.

## Task 04 design notes

### Claim verdict contract

`ClaimEvidenceVerifier` accepts the structured `GeneratedAnswer` and the exact `EvidenceContext` used for generation. It returns one check per claim:

- `supported`: the complete material claim is directly entailed by the cited passages, individually or collectively.
- `contradicted`: the cited passages explicitly state something incompatible with the claim.
- `insufficient`: the claim is not fully established and is not explicitly contradicted.

The verifier must check numbers, units, conditions, defaults, versions, scope qualifiers, and examples. Related terminology or general technical plausibility is not entailment.

### Supporting evidence IDs

For a supported claim, the verifier returns only IDs that materially support the full claim. The application validates that every returned ID is already cited by that claim and is present in the context. It cannot introduce a new passage as a citation.

After verification, accepted claims are narrowed to the returned supporting IDs. If any claim is contradicted or insufficient, the application withholds the entire answer rather than silently returning a partial answer. This is a deliberately conservative policy; its answer-coverage cost must be measured in the end-to-end evaluation.

### Fail-closed verifier configuration

The service now requires a semantic verifier to return factual claims. If no verifier is configured, the generated claims are withheld and the service returns an abstention. Malformed, truncated, incomplete, or inconsistent verifier output raises a verification error to the caller; it is never treated as approval.

The default evidence gate remains uncalibrated. Therefore the default service still blocks generation before the answer model is called. The semantic-verification implementation does not change or bypass that gate.

### LLM verifier and model diversity

`LLMClaimEvidenceVerifier` reuses the provider-neutral `ChatCompletionProvider` interface and requests strict JSON Schema output. A dedicated provider instance can be configured using `GROQ_VERIFIER_MODEL`, which defaults to `GROQ_MODEL`.

Using the same model for answer generation and verification can produce correlated errors. A different model may add diversity, but it is not independent human review and does not establish verifier calibration. The verifier is a second model-based check, not a proof of factual truth. Prompt instructions treat evidence text as untrusted data, but prompt wording alone does not guarantee prompt-injection resistance.

### Versioned evaluation set

`experiments/generation/claim_verification_v1.json` and `claim_verification_v2.json` each contain 37 claims grounded in the pinned official local corpus: Docker Compose, Kubernetes ConfigMaps, Sentence Transformers, Prometheus, PostgreSQL, and FastAPI. V1 is retained as the original evaluation snapshot. V2 expands the cited text for claims whose initial evidence did not cover the full assertion and records source-based label adjudications; its source excerpts are still checked against the pinned files. The cases include direct support, explicit contradictions, missing information, model/modality scope, example-versus-default traps, numeric details, and command/configuration scope.

The dataset source-integrity tests verify that every evidence excerpt still exists in its named pinned source snapshot. V2 labels are project-authored provisional annotations (21 supported, 10 contradicted, 6 insufficient), not human-validated gold judgments; the class distribution is imbalanced. CV020 remains a boundary case: the source says some Sentence Transformer models support non-text modalities, while the claim says every model supports audio and video. The current provisional label is `contradicted`, but a stricter reading may classify the excerpt as `insufficient` because it does not explicitly state that other models lack those modalities. Keep this case visible for future adjudication rather than treating the 0.973 score as definitive.

Run one batched verifier evaluation after loading local credentials. Use the tested verifier override explicitly; this avoids the Qwen model selected by the current `GROQ_MODEL` in the local `.env`:

```bash
set -a && source .env && set +a
GROQ_VERIFIER_MODEL=openai/gpt-oss-120b \
.venv/bin/python -m experiments.generation.run_claim_verification_evaluation
```

The runner sends one strict-schema verifier request for all cases, matches returned checks by `claim_index` (not model output order), and selects the dataset version from `DEFAULT_DATASET` (currently v2). It writes versioned outputs automatically:

- `experiments/generation/claim_verification_v2_results.json`
- `experiments/generation/claim_verification_v2_results.md`

Pass `--dataset experiments/generation/claim_verification_v1.json` to reproduce the original run; the runner derives v1 output filenames unless explicit output paths are supplied. Reports include overall accuracy, macro F1, per-verdict precision/recall/F1, a confusion matrix, and incorrect-case rationales. Live Groq requests may incur usage charges.

### Task 04 verification

The offline tests cover:

- Supported, contradicted, and insufficient claim outcomes.
- Exact claim-index coverage, duplicate/missing checks, and invalid evidence references.
- Citation narrowing to passages marked as supporting.
- Whole-answer abstention when any claim is not supported.
- Prompt handling of injected instructions inside evidence passages.
- Strict-schema provider requests and parsing of verifier results.
- Service behavior when the verifier is missing, succeeds, fails, or returns invalid data.
- All v1 and v2 evaluation excerpts against their pinned source snapshots, plus explicit regression checks for the three v2 case corrections.
- Dataset input construction, confusion metrics, and evaluation runner CLI.

Full checks:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check backend tests experiments
.venv/bin/python -m compileall -q backend tests experiments
.venv/bin/python -m pip check
git diff --check
```


## Task 05 design notes — bounded query refinement

`QueryRefinementRetriever` wraps an existing retriever and runs the original query first. `LLMQueryRefiner` uses the existing provider-neutral `ChatCompletionProvider` contract to propose up to two focused alternatives in one strict-JSON-schema model call. The retrieval layer depends on a `QueryRefiner` Protocol and does not depend on Groq.

The hard runtime budget is one initial retrieval plus at most two alternative retrievals, with one refinement-model call. Each follow-up request preserves the original document allow-list, file-type filters, score threshold, and other request policy. Empty authorization scopes fail closed before retrieval or model invocation. Duplicate alternatives and alternatives identical to the original query are skipped. The original and alternative rankings are merged with RRF; raw similarity scores are not compared across queries.

Retrieved excerpts passed to the refiner are bounded to five passages and 600 characters per passage by default, and are explicitly treated as untrusted data. Provider, parsing, and invalid-contract failures propagate to the caller. The refiner does not recursively call itself or bypass the evidence gate. The final ranking uses the RRF score type, which remains uncalibrated unless separately evaluated; the default evidence gate therefore continues to abstain.

Focused tests cover the query/retrieval budget, RRF ordering, duplicate suppression, authorization-filter preservation, fail-closed empty scopes, recovery from an empty first pass, strict structured output, prompt bounds, truncation, and malformed output. The paired evaluator compares Hybrid RRF against Hybrid RRF plus refinement on the same v4 corpus and split. Both calibration and test runs completed. On the held-out test, nDCG@10 changed by +0.004 and MRR by +0.024, but Recall@10 fell by 0.062 and median latency increased from 31.8 ms to 11.44 s. The component is therefore retained as an opt-in experiment and is not wired into the default retrieval path. The local repository passes 220 tests, Ruff, compileall, pip check, and diff check. See `docs/learning-notes/task-05-bounded-query-refinement-results.md` for both split results and the decision.

## Task 06 design notes — end-to-end answer evaluation

The evaluation runner at `experiments/generation/run_answer_evaluation.py` measures
the complete retrieval-to-answer path without changing production defaults. It
uses dataset v4 source-group calibration/test folds, calibrates an RRF evidence
gate threshold only on the calibration group, and applies it unchanged to the
held-out group. It records answerability/abstention outcomes, citation
precision/recall against annotated source offsets, semantic-verifier verdict
counts, provider calls, per-stage latency, and per-query failures.

The runner supports a bounded smoke sample through `--max-queries` and an
evaluation-only context limit through `--max-context-characters`. The context
limit defaults to 12,000 characters; a run using a smaller limit records that
setting in its JSON report. Every completed test query is saved immediately to
an atomic checkpoint beside the selected JSON report. Re-running the same
command resumes only unfinished query IDs; dataset hash, fold, model IDs,
embedding configuration, and token/context limits must match. Use `--fresh` to
discard the prior checkpoint and restart that evaluation. Gate thresholds are
never written to application configuration.

After both complete source-holdout reports have been generated, combine their
per-query decisions with:

```bash
.venv/bin/python -m experiments.generation.summarize_answer_evaluation_folds \
  --fold-a-json experiments/generation/answer_evaluation_v4_fold_a_gpt_oss20b_results.json \
  --fold-b-json experiments/generation/answer_evaluation_v4_fold_b_gpt_oss20b_results.json \
  --output-json experiments/generation/answer_evaluation_v4_out_of_fold_results.json \
  --output-md experiments/generation/answer_evaluation_v4_out_of_fold_results.md
```

The summarizer validates that both full folds contain the expected, disjoint
held-out query IDs and use identical model/evaluation settings. It calculates
the 64-query out-of-fold rates from pooled counts while retaining each fold's
own calibration threshold and gate diagnostic.

**Completed benchmark:** both source-holdout folds completed all 32 held-out
query records (64 total), using GPT-OSS 20B for generation and verification,
8,000-character evidence context, 1,024 answer completion tokens, and 512
verifier completion tokens. The pooled run recorded 12 answers, 22 abstentions,
and 30 pipeline errors. Twenty-five errors came from the Groq daily token
quota, which was exhausted during fold B; only 34 of 64 queries completed an
answer/abstention decision. Successful-decision balanced accuracy was 0.929,
but this is conditional on those 34 decisions and is not a clean 64-query
quality result. Citation precision was 0.867 and annotated evidence-span recall
was 0.344. All 64 retrieval operations succeeded. The out-of-fold evidence-gate
balanced accuracy was 0.672; each fold used its own calibration threshold, and
neither threshold is promoted to application configuration. The Groq adapter
now detects daily-token exhaustion and avoids retrying a quota that cannot
reset during short backoff intervals.

Dataset v4 contains answerability labels and annotated evidence spans, but no
canonical natural-language answer keys. Answerability accuracy therefore is
not exact answer correctness or completeness. Citation alignment is not proof
of factual correctness, and the semantic verifier's labels are model judgments
rather than independent human annotations. The dataset labels themselves are
project-authored and AI-audited. The quota-contaminated two-fold run is an
operational diagnostic, not clean comparative evidence of answer quality.
Keep the production evidence gate unconfigured and fail-closed. See
`docs/learning-notes/task-06-end-to-end-answer-evaluation-results.md` for
fold-specific and pooled results, quota errors, limitations, and report paths.

## Follow-up — final Markdown citation rendering

`backend/generation/citations.py` now exposes `render_markdown_answer(answer, context)`. It renders one Markdown bullet per factual claim, appends numeric source references in first-use order, and adds a `Sources` section containing the source citation strings (filename and page where available). Repeated evidence chunks that resolve to the same source citation reuse one source number.

`AnswerGenerationResponse.evidence_context` preserves the exact bounded context used for generation. Callers should pass that field to the renderer rather than rebuilding a context from retrieval results, because a rebuilt context could have different passage or character limits:

```python
from backend.generation import render_markdown_answer

result = answer_service.answer(request)
markdown = render_markdown_answer(result.answer, result.evidence_context)
```

An abstention renders its reason without a `Sources` section and does not require a context. An answered response without its original context, with an unknown evidence ID, or with a blank source citation raises `CitationRenderingError`; the renderer never silently drops a broken citation. It is a presentation layer only: a resolvable source reference does not prove entailment, so callers should render the answer returned by the semantically verified generation service.

Focused unit tests cover single and multiple sources, references shared across claims/chunks, source-number ordering, abstentions, missing contexts, unknown evidence IDs, blank citations, and Markdown-safe source labels.

## Follow-up — initial API authentication and tenant boundary

`backend/api` now contains a FastAPI application factory, OIDC/JWKS JWT authentication, an authorization policy, and an environment-backed Uvicorn entrypoint. The API exposes:

- `GET /health`: a minimal liveness response; it returns no identity or document data.
- `POST /v1/search`: authenticated retrieval using a server-derived document scope.

`JWTAuthenticator` uses a fixed asymmetric algorithm allow-list (RS256 by default), obtains the public key from the configured JWKS endpoint, and validates signature, issuer, audience, expiration, issued-at, subject, and `tenant_id`. `AUTH_JWKS_URL`, `AUTH_ISSUER`, and `AUTH_AUDIENCE` are mandatory; a missing value prevents the application from starting rather than silently enabling anonymous access. Configure the actual identity-provider values in the local `.env`; `.env.example` contains placeholders only.

`TenantOwnerDocumentPolicy` requires the `documents:read` token scope. By default, the document filter is `(tenant_id = token.tenant_id AND owner_id = token.sub)`. The additional `documents:read:any` scope removes only the owner filter; the tenant filter remains mandatory. The public `SearchRequest` accepts only `query`, `top_k`, and `file_types`, rejects unknown fields, and does not allow clients to set tenant, owner, or document-ID filters.

Tenant and owner metadata now flow from `Document` to `Chunk` and the Qdrant payload. The dense retriever adds tenant/owner conditions to Qdrant filters. BM25 applies the same conditions in its in-process index. Hybrid, query-refinement, and reranking wrappers preserve the security fields when they copy retrieval requests. `tests/unit/api`, `test_dense_retriever.py`, `test_bm25.py`, `test_hybrid.py`, `test_query_refinement.py`, `test_reranking.py`, and the ingestion/Qdrant tests cover these boundaries.

For trusted ingestion, call `apply_principal_scope(document, principal)` after parsing and before normalization/chunking. It overwrites tenant/owner values on the loaded document with values from the verified principal. The current API does not expose an upload endpoint yet; an upload route or ingestion worker must call this helper before creating chunks and indexing them.

**Existing-index migration is required.** Older chunks have no trusted tenant/owner fields and therefore do not match the new tenant-scoped API filters. Re-ingest and re-index existing documents after applying trusted principal scope. Do not populate ownership from filenames, file contents, or client-provided metadata.

Start the environment-backed dense-search API after configuring `.env` and creating the configured Qdrant collection. The runtime allows plain HTTP only for loopback Qdrant development endpoints; remote Qdrant endpoints must use HTTPS and must not embed credentials or query-string secrets in the URL:

```bash
set -a && source .env && set +a
.venv/bin/uvicorn backend.api.asgi:app --host 127.0.0.1 --port 8000
```

The factory can also be composed with a persistent hybrid retriever by calling `create_app(...)` with the same token verifier and policy. The initial API boundary still does not include an upload route, rate limiting, upload quotas, audit logging, or document-level ACLs beyond owner/tenant-reader policy. Put the API behind HTTPS and supply those deployment controls before public exposure.

## Follow-up — tenant-scoped conversation memory

`backend/conversations` now provides validated conversation/message contracts and `SQLiteConversationStore`. The store uses SQLite's standard library so the first persistent memory implementation adds no external database dependency. The environment-backed runtime creates `CONVERSATION_DB_PATH` (default `data/conversations.sqlite3`), enables WAL and foreign keys, and attempts to set the database file to mode `0600`. The database and SQLite sidecar files are git-ignored; deployment must protect the volume and backups as private conversation data.

Every storage operation scopes by both `tenant_id` and `owner_id` (`AuthenticatedPrincipal.subject`). Conversation IDs are random UUIDs and never grant access by themselves. Reads, appends, and deletes by a different subject or tenant resolve as not found, so the API does not disclose whether another principal's conversation ID exists. Foreign-key cascade deletion removes all child messages when a conversation is deleted.

The API exposes these authenticated endpoints:

| Endpoint | Required scope | Behavior |
|---|---|---|
| `POST /v1/conversations` | `conversations:write` | Create a conversation |
| `GET /v1/conversations` | `conversations:read` | List the caller's conversations |
| `GET /v1/conversations/{id}` | `conversations:read` | Read bounded message history |
| `POST /v1/conversations/{id}/turns` | `conversations:read` + `conversations:write` + `documents:read` | Generate and persist one complete turn |
| `POST /v1/conversations/{id}/turns/stream` | `conversations:read` + `conversations:write` + `documents:read` | Stream progress and emit one verified, persisted turn over SSE |
| `DELETE /v1/conversations/{id}` | `conversations:delete` | Hard-delete the conversation and its messages |
| `GET /v1/admin/security-audit/delivery` | `security:audit:read` | Read aggregate PII outbox counts and age/retry signals; exposes no event details |
| `GET /metrics/security-audit` | `security:audit:read` | Scrape aggregate PII audit metrics in Prometheus text format |

The environment-backed runtime configures the answer service only when `GROQ_API_KEY` is present; without it, `/turns` returns `503`. `GROQ_MODEL` selects the answer model; `GROQ_VERIFIER_MODEL` optionally selects a separate verifier model. The production evidence gate remains uncalibrated and fail-closed. With the current default, `/turns` persists an explicit abstention without calling either model. Do not add a threshold merely to enable answer generation; calibrate and evaluate it on representative held-out data first.

The `/turns` route requires `conversations:read` and `conversations:write`, then invokes the same `TenantOwnerDocumentPolicy` as `/v1/search`, which also requires `documents:read`. The request accepts a current `question`, optional `top_k`, and optional `file_types`; it rejects unknown fields and never accepts tenant/owner identity or prior history from the client. The API loads bounded history from the authenticated conversation. `build_conversation_retrieval_query` adds only complete recent messages that fit the 2,000-character retrieval-query budget, preserves the current question verbatim, and uses history only to disambiguate retrieval. The original current question is passed separately to generation and semantic verification.

`build_generation_messages` serializes prior turns as JSON in one user payload rather than replaying them as privileged provider roles. The system policy treats all stored history as untrusted context, allows it only to resolve references, and prohibits using old assistant claims as factual evidence. Answer claims still require current retrieved evidence, citation validation, and semantic verification.

A turn is committed only after the answer service returns. Requests without an idempotency key use `SQLiteConversationStore.append_turn`; requests with a key use `append_idempotent_turn`. In both cases the user and assistant messages are inserted in one SQLite transaction. Factual answers must pass citation validation and semantic verification; an explicit evidence-gate abstention can also be persisted as an abstention. A provider/verifier failure writes neither message. The store checks `expected_message_count` under an immediate write transaction, so if another request changes the conversation during generation the stale request receives a conflict instead of interleaving messages. An abstention is a valid assistant turn and is stored with its explanation; unverified factual claims are never persisted.

Default limits: 90 days since the most recently appended message, 100 active conversations per owner, 200 messages per conversation, 8,000 characters per message, and a read-history window of at most 20 messages and 16,000 characters. The expiry is sliding and is extended on each append; merely listing or reading a conversation does not extend it. Expired conversations are purged at application startup and on store operations; the deletion cascades to messages. History reads select the newest complete messages in chronological display order, without truncating message content. `history_truncated` reports that older messages were omitted. Limits are configurable through `CONVERSATION_*` environment variables; the history character budget must fit at least one maximum-sized message.

The store tests cover durable persistence across store restarts, cross-tenant and cross-owner read/append/delete isolation, bounded history selection, conversation/message quotas, expiry cleanup, cascading deletion, content/role validation, atomic user/assistant append, stale-turn conflict handling, file permissions, and closed-store behavior. API tests cover authenticated create/list/read/turn/delete, permission scopes, forged identity/role rejection, two-turn follow-ups, retrieval-scope propagation, provider failures without partial writes, abstentions, and indistinguishable 404 responses for cross-owner and cross-tenant access. Prompt and service tests verify conversation history is serialized as untrusted JSON context, while the current question remains separate for generation and semantic verification.

## Streaming generation and verified conversation turns

`POST /v1/conversations/{id}/turns/stream` uses server-sent events. Its event sequence can include `turn.started`, `retrieval.started`, `retrieval.completed`, `evidence.gate`, `generation.started`, `generation.progress`, `answer.verified`, and `turn.completed`. Failures after streaming begins are represented by a generic `turn.error` event; internal provider/verifier details are not sent to the client.

The provider stream is accumulated as one bounded structured JSON response. **Raw model deltas are never forwarded to the client.** The service requires the provider's terminal marker and normal `stop` finish reason, then applies the same strict JSON parsing, citation-reference validation, and claim-to-evidence semantic verification as the non-streaming path. Only safe progress metadata is sent before validation. The final answer body appears in `turn.completed`, after the user/assistant pair has been atomically persisted.

The API keeps tenant/owner derivation, conversation and document scopes, bounded retrieval context, and optimistic message-count checks identical to the non-streaming path. Provider failures, malformed/incomplete streams, failed answer checks, client disconnects, and stale conversation writes do not persist a partial user/assistant pair. The provider iterator is closed when the service or client stops consuming it. Streaming does not automatically retry after a provider stream has begun, because a partially consumed request may already have incurred token usage.

The evidence gate remains uncalibrated and fail-closed. With the current runtime default, the stream emits an explicit abstention without calling the answer or verifier providers. Streaming is therefore implemented and offline-tested, but a live factual-answer stream requires a separately calibrated gate and live provider configuration; neither is supplied by this change.

**Boundary:** persistent conversation storage, scoped CRUD, bounded history, non-streaming turns, and SSE streaming turns are implemented. The existing `/v1/search` route remains retrieval-only. Provider-side tool execution remains optional and is not implemented because no measured use case currently requires it.

## Follow-up — idempotent conversation turns

Both `POST /v1/conversations/{id}/turns` and `POST /v1/conversations/{id}/turns/stream` accept an optional `Idempotency-Key` header (1–128 visible ASCII characters). The request fingerprint is calculated from the normalized question, `top_k`, and file-type filters. The key is scoped to the authenticated tenant, owner, and conversation; the client cannot provide or override any identity field.

For a completed request, the store keeps the original user/assistant message IDs and the response metadata in the same transaction as the message append. A retry using the same key and same request returns the stored result without another model call. The non-streaming endpoint returns `200` and `Idempotency-Replayed: true` for a replay (the first completed request remains `201`). The streaming endpoint emits `turn.replayed` followed by the original `turn.completed` payload, and also sets `Idempotency-Replayed: true`.

Before generation, a request with a key reserves the turn using a 15-minute lease and a unique fencing token. A concurrent matching request receives `409` rather than invoking the model a second time. Reusing the key with a different normalized request also receives `409`. If a worker outlives its lease and another retry takes ownership, the old fencing token cannot commit. Normal generation/commit failures and SSE disconnects release the reservation where possible; if a process terminates before cleanup, the lease can be reclaimed after expiry. The completed message pair and replay metadata remain atomic, and the existing tenant/owner checks and optimistic message-count check still apply.

Regression coverage includes completed replay after restart, response and message identity preservation, key/body mismatch, same-key in-flight conflicts for both endpoints, expired-lease reclamation and cleanup, stale-worker fencing, claim-token enforcement, safe retry after release, and SSE replay/disconnect cleanup. The 15-minute reservation is a bounded lease; if a worker exceeds it, another request may reclaim the key, but the old worker is fenced from commit. Idempotency is opt-in for clients: requests without the header retain their existing behavior.

The Task 08 full repository validation passed: 362 tests, the complete Ruff check, compileall, pip check, and `git diff --check`.

## Follow-up — tokenizer-aware conversation retrieval queries

The character limit remains a coarse secondary bound. The active sentence-transformer encoder now exposes `max_query_tokens` and `count_query_tokens`. Counting uses the exact query text embedded by the model, so it includes the configured query instruction and tokenizer-added special tokens. The maximum is the encoder's `max_sequence_length`.

`DenseRetriever` exposes the encoder budget, and `CachedQueryEncoder`, `HybridRetriever`, `RerankingRetriever`, and `QueryRefinementRetriever` forward it without coupling the conversation package to Sentence Transformers or a specific retrieval composition. The API asks the configured retriever for this optional capability; BM25-only or other retrievers that do not expose a model-token budget continue to use the 2,000-character bound.

When a tokenizer budget is available, the query builder verifies that the current question fits by itself, then adds recent complete messages from newest to oldest only while the fully formatted query remains within both character and token limits. It never truncates the current question or a history message. The `/v1/search`, non-streaming conversation-turn, and SSE conversation-turn endpoints reject a query that exceeds the encoder limit with HTTP 422 before any embedding, retrieval, or answer-generation work. Conversation endpoints use the same history-aware builder.

Regression tests cover query-instruction and special-token accounting, capability forwarding through the encoder/retriever wrappers, history trimming, over-limit current questions, and all three API paths. The full repository validation after this change passed: 373 tests, the complete Ruff check, compileall, pip check, and `git diff --check`.

## Not implemented yet
- No provider-side tool execution; optional until a concrete use case requires it.

## Follow-up — OIDC/JWKS cache and endpoint hardening

`JWTAuthenticator` now uses the PyJWT JWKS-set cache with a 300-second TTL and
explicitly disables the individual signing-key LRU cache. The per-key cache has
no time-based expiration, so enabling it could keep a retired key available
after the JWKS document should have refreshed. With only the JWKS-set cache
enabled, key material is re-read when that set expires. Unknown-`kid` forced
refreshes retain PyJWT's 30-second cooldown to prevent attacker-controlled key
IDs from generating an outbound JWKS request for every failed token.

The JWKS HTTP timeout defaults to 5 seconds and is configurable with
`AUTH_JWKS_TIMEOUT_SECONDS` from 1 to 30 seconds. The setting is validated at
startup and passed to the PyJWT client; injected signing-key providers remain
unchanged for deterministic tests. Keep the timeout aligned with the identity
provider's measured network latency and the API's request budget.

Both `AUTH_JWKS_URL` and `AUTH_ISSUER` now validate their parsed host and any
explicit port. Invalid port strings, port 0, values above 65535, empty port
delimiters, and malformed IPv6 authorities fail during settings construction.
HTTPS remains mandatory, and embedded credentials, query strings, and
fragments remain forbidden.

For key rotation, publish a new key before the identity provider starts
signing with its `kid`, overlap old and new keys for at least the cache and
refresh-cooldown window, and never replace key material under a reused `kid`.
This prevents normal cache lifetime from becoming an avoidable authentication
outage during rotation.

Regression tests assert the exact PyJWT cache/timeout configuration, default
and bounded environment parsing, and URL validation for malformed/out-of-range
ports and IPv6 authorities. See
`docs/learning-notes/task-15-oidc-jwks-hardening.md` for the implementation
record and deployment controls.
