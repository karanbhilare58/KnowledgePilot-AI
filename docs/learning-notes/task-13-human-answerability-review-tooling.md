# Task 13 — independent human answerability review tooling

## Problem

Task 12 created two blinded worksheets for the 64 external dataset-v4 questions. The repository had a validator and agreement report for the older relevance-qrel worksheets, but those tools use different verdicts and columns. Reusing them for question-level answerability review would produce invalid metrics and weak source-integrity checks.

## Implemented workflow

Run from the repository root:

```bash
.venv/bin/python -m experiments.retrieval.validate_human_answerability_reviews
```

The command reads `HUMAN_ANSWERABILITY_REVIEWER_1.csv` and `HUMAN_ANSWERABILITY_REVIEWER_2.csv`, validates the 64 question IDs and pinned origin metadata, checks the frozen 14-document corpus reference, requires one stable reviewer ID per worksheet, and verifies each quoted evidence span exists exactly in the named corpus document. Multiple evidence paths, locators, and quotes are paired by position and separated with a line containing `---`. A `conflicting` verdict requires at least two exact evidence quotes.

The report calculates exact agreement and nominal Cohen's kappa over the four verdicts (`sufficient`, `insufficient`, `conflicting`, `ambiguous`) using only rows marked `reviewed` by both distinct reviewers. Pending, flagged, and singly reviewed rows do not enter the agreement calculation. Disagreements, `needs_adjudication` rows, and low-confidence dual reviews enter a separate third-reviewer queue.

Default outputs are written under `experiments/retrieval/corpus/`:

- `HUMAN_ANSWERABILITY_AGREEMENT.json`
- `HUMAN_ANSWERABILITY_AGREEMENT.md`
- `HUMAN_ANSWERABILITY_ADJUDICATION_QUEUE.csv`

Alternative paths can be supplied with `--output-json`, `--output-md`, and `--adjudication-csv`. Use `--require-complete` to return a non-zero exit code while reviews remain incomplete, flagged, low-confidence, disputed, or invalid.

## Integrity boundaries

The validator does not change either reviewer worksheet or `evaluation_dataset_v4.json`. It checks exact quotations against normalized repository content; it cannot prove that reviewers interpreted the evidence correctly or that an external source has not changed upstream. The two review files must be distributed separately, completed independently, and returned without pre-discussion. Reviewer IDs are attributable aliases, not identity verification.

This review remains retrospective. Cohen's kappa is descriptive and is not a measure of truth. The 64 questions cannot be treated as an untouched test set, and neither agreement nor adjudication alone authorizes enabling the runtime evidence gate. A larger, newly sampled source-document holdout is still required.

## Tests

Unit tests cover pending worksheets, pinned metadata, exact quote validation across the full corpus, invalid paths and fabricated quotes, reviewer identity consistency, independent reviewer IDs, nominal kappa, disagreement queues, low-confidence adjudication, and the blinded 64-row worksheets.