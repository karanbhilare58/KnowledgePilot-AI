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

**Task 02 — Provider adapter, structured-output parsing, and prompt policy: complete (44 generation tests; 166 repository tests passing at Task 02 close).**

- Provider-neutral chat request/response models and `ChatCompletionProvider` Protocol.
- Groq Chat Completions adapter over the documented HTTP API, using `httpx`.
- Explicit request timeout and bounded retry behavior for transient failures.
- JSON Object Mode for requests without a schema, and strict JSON Schema mode when an application schema is supplied.
- Prompt policy that treats retrieved passage text as untrusted data.
- Fake-provider, prompt, parser, and mocked HTTP contract tests.

**Task 03 — Retrieval-to-answer orchestration with fail-closed evidence gating: complete (55 generation tests; 177 repository tests passing).**

- `AnswerGenerationService` connects retrieval, the evidence gate, bounded context construction, the provider, strict output parsing, and citation-reference validation.
- The default service creates an uncalibrated `EvidenceSufficiencyGate`; it abstains before the provider is called.
- Empty retrieval, below-threshold evidence, and unusable contexts abstain without a model request.
- Claims citing IDs outside the supplied context are withheld and converted to an explicit abstention.
- Provider and parsing failures propagate to the caller rather than being disguised as successful answers.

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

It uses `GROQ_API_KEY` for authentication and `GROQ_MODEL` as an optional model override. If the variable is unset or empty, it defaults to `openai/gpt-oss-120b`; update this default only after checking Groq's current production model catalogue and the account's model permissions. The adapter uses the `max_completion_tokens` request parameter, not the deprecated `max_tokens` alias.

The adapter uses `httpx` directly rather than adding a provider SDK dependency. This keeps the HTTP boundary small and allows deterministic request/response tests with `httpx.MockTransport`.

### Structured output mode and local validation

The provider uses JSON Object Mode when a request has no response schema. The answer-generation service supplies `GENERATED_ANSWER_JSON_SCHEMA`, so the Groq adapter selects **strict JSON Schema mode** for the production default model. The schema marks all fields as required and closes every object with `additionalProperties: false`, as required by Groq's strict mode.

The current default model is `openai/gpt-oss-120b`. Groq lists it as a production model and supports strict JSON Schema output for it. Qwen 3.8 27B also supports strict schema output, but its current model card marks it Preview; keep it as an experiment rather than the production default. Model availability and account permissions must still be checked in the Groq Console.

Strict structured output guarantees the response shape, not factual correctness or entailment. Local Pydantic validation remains enabled, followed by citation-reference validation and (in Task 04) semantic support verification.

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

Authentication failures and ordinary 4xx request errors are not retried. Exhausted 429 responses raise a rate-limit exception; exhausted network/5xx failures raise an availability exception. The retry policy is deliberately bounded so one generation attempt cannot loop indefinitely.

### Local configuration

The project default is `openai/gpt-oss-120b`. If `GROQ_MODEL` is unset or empty, the adapter uses this default. An explicit `GROQ_MODEL` overrides it. The adapter reads process environment variables; it does not automatically load `.env`.

```bash
# Keep the key local; never commit .env.
cp .env.example .env
# Edit .env and set GROQ_API_KEY. The model default is already configured.
set -a && source .env && set +a
```

Verify configuration without printing the key:

```bash
test -n "$GROQ_API_KEY" && echo "GROQ_API_KEY is set"
printf 'GROQ_MODEL=%s\\n' "${GROQ_MODEL:-openai/gpt-oss-120b}"
```

The model must still be enabled for the Groq account. Check model access and rate limits in the Groq Console before making a live request.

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

The response preserves the retrieval result and gate decision for traceability. Provider/model identifiers and the citation-validation report are included when a provider call occurs. Provider/network and structured-output failures are raised to the API boundary; they are not rewritten as normal model abstentions.

### Fail-closed behavior is intentional

The default `EvidenceSufficiencyGate()` has no configured thresholds. Therefore the default service is expected to abstain for any non-empty retrieval response with an `uncalibrated` decision. This is not a broken integration: it proves that the runtime does not bypass the safety boundary.

The test suite injects a small threshold only to exercise the downstream orchestration path. That test threshold is synthetic test configuration, not a calibrated project threshold and must not be copied into application configuration. Do not create a production threshold merely to force the LLM path to run. The existing grouped out-of-fold evaluation is too small to establish a reliable production operating point.

### Example wiring

The caller must supply a retriever that has already been constructed with the desired index and an authorization-derived document allow-list:

```python
from backend.generation import AnswerGenerationService
from backend.generation.providers.groq import GroqChatCompletionProvider
from backend.retrieval import RetrievalRequest

provider = GroqChatCompletionProvider()  # Reads GROQ_API_KEY and GROQ_MODEL.
answer_service = AnswerGenerationService(
    retriever=hybrid_retriever,
    provider=provider,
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

## Not implemented yet

- No semantic claim-to-passage entailment verifier.
- No bounded agentic retrieval/refinement loop or conversation memory.
- No final Markdown citation renderer.
- No streaming generation or provider-side tool execution.
- No production authorization or tenant boundary; this remains an API-layer responsibility.
