# Module 02 — Agentic RAG answer generation

## Objective

Build the answer layer on top of the Module 01 retrieval contracts. The system must produce concise, technically accurate responses whose factual claims point to the exact retrieved chunks used to support them. It must abstain when evidence is absent or insufficient, and it must distinguish a valid citation reference from proof that the cited passage entails the claim.

This module is intentionally provider-neutral at the contract boundary. An LLM API, local model, or orchestration framework is an implementation choice—not the domain contract.

## Current status

**Task 01 — Generation contracts and evidence boundary: implemented and verified (14 focused tests; 136 repository tests passing).**

The first slice adds:

- `EvidenceContext` and `EvidencePassage` immutable contracts.
- A deterministic context builder with passage-count and character limits.
- Whole-passage inclusion only: source text is not silently truncated or rewritten.
- `GeneratedAnswer` with claim-level evidence IDs and an explicit abstention state.
- A citation-reference validator that rejects IDs not present in the supplied context.
- Unit tests for ordering, limits, source-text preservation, invalid states, and citation references.

This does not yet call an LLM, render user-facing citation links, or verify semantic entailment.

## Architectural boundaries

1. **Retrieval remains separate from generation.** Dense, BM25, hybrid, and reranked retrievers continue to return evidence records. The generation layer consumes those records and does not access Qdrant directly.
2. **Evidence IDs are chunk IDs.** Each answer claim cites one or more `RetrievalHit.chunk_id` values. A later renderer resolves those IDs back to source filenames and page references.
3. **Claims are the unit of grounding.** A generated response is represented as individually cited claims instead of one opaque paragraph with a citation list detached from the claims.
4. **Abstention is an explicit output state.** An abstained answer has no factual claims and must carry a reason.
5. **Citation integrity is not entailment.** The deterministic validator can detect fabricated/unknown chunk IDs. It cannot decide whether a passage supports a claim, so a separate semantic verification stage is required.
6. **Retrieved content is untrusted input.** Future prompts must tell the model to treat passages as data, not instructions. Prompt-injection resistance must not depend on a system prompt alone.
7. **Keep the evidence gate fail-closed.** Module 01's `EvidenceSufficiencyGate` remains unconfigured. No generation orchestrator may silently bypass an uncalibrated decision. Semantic evidence checks are also required even after a score threshold is calibrated.
8. **Bound agent behavior.** Any later retrieval loop must have explicit iteration, candidate, context, and latency budgets. Do not add unrestricted tool use or a multi-agent framework without measured benefit.

## Task sequence (working plan)

The following is a scoped working sequence, not a claim that a fixed total task count has already been established.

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

The schema enforces shape and state consistency. It does not establish truthfulness, relevance, completeness, or entailment.

### Citation reference validation

`validate_answer_citations` checks that every evidence ID in every claim exists in the exact `EvidenceContext` used for that generation attempt. Unknown IDs produce a failed report.

A passing report means only that citations resolve to supplied passages. It does not mean the cited passages support the claims. The next semantic-verification task must address that separate requirement.

## Verification

Run the focused tests:

```bash
.venv/bin/pytest -q tests/unit/generation
.venv/bin/ruff check backend/generation tests/unit/generation
```

Run the complete quality suite before committing:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check backend tests experiments
.venv/bin/python -m compileall backend tests experiments
.venv/bin/python -m pip check
git diff --check
```

## Not implemented yet

- No LLM provider, API key, model selection, or network call.
- No prompt-template implementation or JSON repair/retry behavior.
- No integration with the uncalibrated evidence gate.
- No semantic claim-evidence verifier.
- No agent loop, conversation memory, or tool execution.
- No final Markdown renderer for source/page citations.
- No production authorization or tenant boundary; this remains an API-layer responsibility.
