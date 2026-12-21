# Human qrel review agreement

- Dataset version: 4.0.0
- Generated (UTC): 2026-12-21T17:08:25.644842+00:00
- Review status: **in_progress**
- Reviewer IDs: not set / not set

## Coverage

| Measure | Count |
|---|---:|
| Expected questions | 64 |
| Reviewed by both | 0 |
| Aligned | 0 |
| Disputed | 0 |
| Reviewer-flagged | 0 |
| Pending or missing | 64 |
| Adjudication queue | 0 |

## Inter-reviewer agreement

- Answerability (nominal Cohen's kappa): not estimable
- Evidence grade (quadratic-weighted Cohen's kappa): not estimable

Kappa is calculated only for rows marked `reviewed` by both reviewers. A kappa value is not a measure of source truth or reviewer correctness. Low sample counts and label prevalence can materially affect interpretation.

## Adjudication

No rows currently qualify for the adjudication queue.

## Validation issues

- Reviewer 1 worksheet must identify exactly one reviewer_id
- Reviewer 2 worksheet must identify exactly one reviewer_id

## Guardrails

Agreement statistics are descriptive and apply only to rows reviewed by both distinct reviewers. They do not establish label truth. The canonical dataset is not modified; adjudication and a separate untouched test set are still required before gate calibration.

The report does not merge reviewer labels into `evaluation_dataset_v4.json`. After adjudication, record resolved labels and rationale in a separate adjudication log, then create a new untouched test split before any runtime evidence-gate calibration.
