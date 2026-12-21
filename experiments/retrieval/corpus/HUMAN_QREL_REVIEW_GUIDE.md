# Independent human qrel review — dataset v4

> **Legacy / optional:** This worksheet workflow is retained for a future research
> extension only. The active project validation path is the AI source-grounded audit
> in `AI_QREL_REVIEW.csv`, checked by `experiments.retrieval.validate_ai_qrel_review`.
> Completing these human worksheets is not required for the current project scope.

## Purpose

Dataset v4 contains 64 AI-authored external questions: 32 provisionally answerable and 32 provisionally unsupported. This legacy worksheet process is optional; the active project uses the completed AI source-grounded audit and deterministic validator. Neither process alone establishes externally verified gold labels or a production-safe evidence threshold.

## Review files

Two blinded worksheets are provided:

- `HUMAN_QREL_REVIEWER_1.csv`
- `HUMAN_QREL_REVIEWER_2.csv`

Each contains the same 64 questions, source title, exact pinned upstream URL, commit SHA, and source file path. They intentionally **do not show** the model's provisional answerability labels or evidence passages. Keep the two reviews independent: reviewers should not compare answers until both worksheets are complete.

`HUMAN_QREL_REVIEW.csv` is the earlier unblinded model-qrel audit worksheet. Keep it for traceability, but use the two blinded files as the primary independent review records.

## What each reviewer must do

For every row, open the exact `source_url` revision (not the current default branch), read enough surrounding context to understand the claim, then fill:

| Field | Required value |
|---|---|
| `reviewer_answerability` | `supported`, `partial`, or `unsupported` |
| `reviewer_grade` | Integer `0`, `1`, `2`, or `3` |
| `reviewer_evidence_or_reason` | Exact source quotation for supported/partial, or a concise reason for unsupported |
| `reviewer_notes` | Optional explanation, ambiguity, page limitation, or concern |
| `reviewer_id` | One stable reviewer identifier or initials, repeated consistently on every reviewed row in that worksheet; Reviewer 1 and Reviewer 2 must use different identifiers |
| `review_status` | `reviewed` when the row is completed; `needs_adjudication` when the reviewer cannot decide confidently; otherwise leave `pending` |

### Answerability definitions

- **supported:** the pinned source page/chapter contains enough information to answer the complete question.
- **partial:** the source supports part of the question but leaves a material part unanswered or ambiguous.
- **unsupported:** the pinned source page/chapter does not provide evidence that answers the question.

Judge the scope printed in each row. An `unsupported` judgment means unsupported by that exact pinned page/chapter; it does not mean that the fact is absent from all documentation, versions, or deployment configurations.

### Evidence grade definitions

- **3 — direct and complete:** an explicit passage directly answers the full question.
- **2 — supported by synthesis:** the answer is supported by combining one or more passages or a modest inference that is unambiguous from the source.
- **1 — weak or partial:** related evidence exists, but it is incomplete, indirect, or does not fully answer the question. Normally classify this as `partial`.
- **0 — no supporting evidence:** the source page/chapter does not support an answer. Use with `unsupported`.

Use these consistency rules:

- `supported` requires grade `2` or `3`.
- `partial` requires grade `1` or `2`.
- `unsupported` requires grade `0`.

### Recording evidence

For `supported` or `partial`, paste the exact passage(s) into `reviewer_evidence_or_reason`. Preserve the source wording; multiple quotations must be separated by a line containing exactly `---` so the validation script can check each quote against the normalized source text. Include enough text to support the actual answer, not just a keyword match.

For `unsupported`, write a short explanation of what information is missing from the pinned page/chapter. Do not paste the model's provisional reason.

Choose `needs_adjudication` when wording is ambiguous, the document appears incomplete, or there is disagreement about what the question asks. Explain the issue in `reviewer_notes`.

## Independence and adjudication workflow

1. Give Reviewer 1 only `HUMAN_QREL_REVIEWER_1.csv` and Reviewer 2 only `HUMAN_QREL_REVIEWER_2.csv`.
2. Each reviewer independently examines all 64 rows against their pinned sources. Do not show the other review or the provisional labels during initial annotation.
3. Run the validator after both files are returned:

   ```bash
   .venv/bin/python -m experiments.retrieval.validate_human_qrels
   ```

4. The validator checks row coverage, unchanged question/source metadata, allowed values, reviewer identity attribution, grade/answerability consistency, and whether quoted evidence exists in the normalized source. It also reports answerability and grade disagreements.
5. Generate the agreement report and third-reviewer queue with `.venv/bin/python -m experiments.retrieval.summarize_human_qrel_agreement`. It writes `HUMAN_QREL_AGREEMENT.json`, `HUMAN_QREL_AGREEMENT.md`, and `HUMAN_QREL_ADJUDICATION_QUEUE.csv`. Cohen's kappa is calculated only for rows marked `reviewed` by both distinct reviewers; answerability uses nominal kappa and evidence grades use quadratic-weighted kappa. Pending rows are not treated as disagreements.
6. Discuss every queue row with a third reviewer or agreed adjudicator. Record the resolved judgment and rationale in a separate adjudication log. Do not edit the original blinded reviewer worksheets to force agreement.
7. After all rows are resolved, run:

   ```bash
   .venv/bin/python -m experiments.retrieval.validate_human_qrels --require-complete
   ```

## Important limits

- A validator can check formatting, source metadata, and exact text matches. It cannot decide whether a human interpretation is correct.
- Two reviewers agreeing does not automatically make a label correct; disputed and multi-part questions still need careful adjudication.
- Do not use these labels to configure the runtime `EvidenceSufficiencyGate` until the review is complete, disagreements have been resolved, the dataset has been checked again, and a suitably representative untouched test set is available.
- Do not mark rows `reviewed` unless a person actually inspected the pinned source and completed the required fields.