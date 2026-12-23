# Task 12 — pre-generation question evidence sufficiency

## Problem

The retrieval score gate is a first-stage filter, not an entailment test. A highly ranked passage can discuss the right topic while failing to establish the exact fact requested. The v4 retrieval audit exposed this distinction: false acceptances were topical, same-source matches rather than cross-source contamination. The answer model therefore needs a separate evidence check before it is called.

## Implemented pipeline

The answer path now has four explicit stages:

1. **Retrieval score gate:** applies only an explicitly configured, per-score-type threshold. The default remains unconfigured and fail-closed.
2. **Question evidence sufficiency:** `QuestionEvidenceVerifier` checks the original current question against the bounded passages before answer generation. It returns one of `sufficient`, `insufficient`, `conflicting`, or `ambiguous`.
3. **Answer generation and structural citation validation:** generation occurs only after a valid `sufficient` verdict; every generated citation must still refer to a passage in the supplied context.
4. **Post-generation claim verification:** the existing `ClaimEvidenceVerifier` still evaluates every generated factual claim against its cited passages. A non-supported claim withholds the complete answer.

The model-backed pre-generation implementation is `LLMQuestionEvidenceVerifier` in `backend/generation/question_evidence.py`. It uses temperature zero and a strict JSON schema. A `sufficient` response must cite one or more evidence IDs that exist in the exact bounded context; unknown IDs, malformed responses, provider errors, missing verifier configuration, and every non-sufficient verdict block answer generation. The question verifier receives the original current question and passage payload only; stored conversation history is not treated as factual evidence.

Passage content is explicitly treated as untrusted data, and the prompt requires complete coverage of every part, qualifier, number, unit, comparison, and time period. Example values cannot be generalized into defaults. The prompt is a model instruction, not a formal proof: model-verifier false accepts remain possible and require empirical validation.

The synchronous and SSE paths use the same policy. SSE emits `question.evidence` before `generation.started`, and answer content is not streamed until the existing citation and claim checks complete. The API runtime wires the pre-generation verifier and existing claim verifier to the dedicated verifier provider, separate from the answer-generation provider.

## Tests

Unit tests cover all four verdicts, required and forbidden evidence IDs, unknown IDs, malformed JSON, incomplete provider finishes, strict schema configuration, question/context mismatch, untrusted passage instructions, missing verifier configuration, verifier exceptions, pre-generation blocking, and SSE event ordering.

Run the focused tests with:

```bash
.venv/bin/python -m pytest -q \
  tests/unit/generation/test_question_evidence.py \
  tests/unit/generation/test_generation_service.py \
  tests/unit/generation/test_semantic_verification.py
```

## Independent answerability review

Two separate blinded reviewer worksheets are generated for the 64 external dataset-v4 questions:

- `experiments/retrieval/corpus/HUMAN_ANSWERABILITY_REVIEWER_1.csv`
- `experiments/retrieval/corpus/HUMAN_ANSWERABILITY_REVIEWER_2.csv`
- `experiments/retrieval/corpus/HUMAN_ANSWERABILITY_REVIEW_GUIDE.md`

Both contain the same 64 question IDs and origin-source commit metadata. Neither includes provisional answerability labels, qrels, retrieval scores, or previous gate results. Reviewers must judge the full declared 14-document corpus, not only the origin source shown in a row. Internal repository documents are pinned to `e149afef30cc4d6371ed5dca363646b81cd16ddd`; external documents use the immutable source commits in the dataset metadata.

This is a retrospective review: query wording and retrieval failures were already inspected during development. Independent annotation can detect provisional-label errors and disagreement, but these questions do not become an untouched test set. After adjudication, a larger newly sampled source-document holdout is still required.

## Production boundary

The runtime `EvidenceSufficiencyGate` remains unconfigured and fail-closed. Do not set a score threshold based only on the current eight-source, AI-authored dataset or this retrospective review. The LLM verifier is another fallible classifier, not a substitute for an untouched human-reviewed evaluation set, a predeclared false-acceptance target, or monitoring. Existing claim verification remains a second layer rather than being replaced by this task.