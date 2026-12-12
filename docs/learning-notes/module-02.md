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

**Task 02 — Provider adapter, structured-output parsing, and prompt policy: complete (44 generation tests; 166 repository tests passing).**

- Provider-neutral chat request/response models and `ChatCompletionProvider` Protocol.
- Groq Chat Completions adapter over the documented HTTP API, using `httpx`.
- Explicit request timeout and bounded retry behavior for transient failures.
- JSON Object Mode request plus strict local JSON/Pydantic validation.
- Prompt policy that treats retrieved passage text as untrusted data.
- Fake-provider, prompt, parser, and mocked HTTP contract tests.

No live Groq request has been made; tests use local fakes and `httpx.MockTransport`.

## Architectural boundaries

1. **Retrieval remains separate from generation.** Dense, BM25, hybrid, and reranked retrievers return evidence records. The generation layer consumes those records and does not access Qdrant directly.
2. **Evidence IDs are chunk IDs.** Each answer claim cites one or more `RetrievalHit.chunk_id` values. A later renderer resolves those IDs to source filenames and page references.
3. **Claims are the unit of grounding.** Each factual statement carries its own evidence IDs.
4. **Abstention is explicit.** An abstained answer has no factual claims and must carry a reason.
5. **Citation integrity is not entailment.** The deterministic validator catches fabricated or unknown chunk IDs. It cannot decide whether a cited passage supports a claim.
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
| 04 | Claim-to-evidence semantic verification | Positive/negative test cases and a versioned verification evaluation |
| 05 | Bounded agentic retrieval/refinement loop | Measured improvement over one-pass retrieval within explicit budgets |
| 06 | End-to-end answer evaluation and operational benchmarks | Answer correctness, citation precision/recall, abstention, latency, and failure reports |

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

`ChatCompletionProvider` is a Python Protocol with one synchronous method:

```python
complete(request: ChatCompletionRequest) -> ChatCompletionResponse
```

The request contains validated chat messages, temperature, and `max_completion_tokens`. The normalized response contains text content, model ID, finish reason, and provider ID. A fake implementation can satisfy the same interface without inheriting from a base class or accessing a network.

This avoids making the domain generation code depend directly on Groq. A second provider can implement the same Protocol later.

### Groq adapter

`GroqChatCompletionProvider` sends non-streaming requests to:

```
https://api.groq.com/openai/v1/chat/completions
```

It uses `GROQ_API_KEY` for authentication and `GROQ_MODEL` for model selection. Model IDs are not hard-coded because the available model catalogue and account permissions can change. The adapter uses the `max_completion_tokens` request parameter, not the deprecated `max_tokens` alias.

The adapter uses `httpx` directly rather than adding a provider SDK dependency. This keeps the HTTP boundary small and allows deterministic request/response tests with `httpx.MockTransport`.

### Structured output mode and local validation

The adapter requests Groq **JSON Object Mode**. This is selected for broad model compatibility. Groq's documentation distinguishes this from strict JSON Schema mode: JSON Object Mode targets valid JSON syntax but does not enforce the application's schema; strict JSON Schema mode is limited to a smaller supported-model set. Re-check the current supported-model list before changing modes.

Official references:

- [Groq Chat Completions API](https://console.groq.com/docs/api-reference)
- [Groq Structured Outputs and JSON Object Mode](https://console.groq.com/docs/structured-outputs)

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

Authentication failures and ordinary 4xx request errors are not retried. Exhausted 429 responses raise a rate-limit exception; exhausted network/5xx failures raise an availability exception. The retry policy is deliberately bounded so one generation attempt cannot loop indefinitely.

### Local configuration

Copy the example file and set credentials locally. Do not commit `.env` or a real API key.

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY and GROQ_MODEL.
set -a && source .env && set +a
```

The adapter reads process environment variables; it does not automatically load `.env`. The model must be an active model ID enabled for the Groq account.

### Task 02 verification

Focused tests:

```bash
.venv/bin/pytest -q tests/unit/generation
.venv/bin/ruff check backend/generation tests/unit/generation
```

The tests cover prompt policy and evidence serialization, valid/invalid model output, truncation rejection, unknown JSON fields, fake-provider protocol compatibility, Groq request construction, timeout/retry behavior, authentication/rate-limit handling, and malformed API responses. They do not make paid network requests.

Full checks:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check backend tests experiments
.venv/bin/python -m compileall -q backend tests experiments
.venv/bin/python -m pip check
git diff --check
```

## Not implemented yet

- No service integrating retrieval, the evidence sufficiency gate, and answer generation.
- No semantic claim-to-passage entailment verifier.
- No bounded agentic retrieval/refinement loop or conversation memory.
- No final Markdown citation renderer.
- No streaming generation or provider-side tool execution.
- No production authorization or tenant boundary; this remains an API-layer responsibility.
