# Independent human answerability review — dataset v4

## Purpose and status

This is a retrospective, blinded human review of the 64 external questions in retrieval evaluation dataset v4. The retrieval failures and questions have already been inspected during development, so these worksheets are **not a pristine untouched test set**. Independent annotation can expose label errors and measure reviewer agreement, but it cannot by itself establish production readiness or justify enabling the runtime evidence gate.

The dataset contains 14 declared documents. Review every question against the **entire frozen 14-document corpus**, not only the question's `origin_source_path`. That origin field is provenance for how the question was constructed; it is not a restriction on where an answer may be found.

## Review files and frozen corpus

- `HUMAN_ANSWERABILITY_REVIEWER_1.csv`
- `HUMAN_ANSWERABILITY_REVIEWER_2.csv`
- Dataset manifest: `../evaluation_dataset_v4.json`
- Corpus source inventory: `SOURCES.md`
- Repository corpus snapshot: commit `e149afef30cc4d6371ed5dca363646b81cd16ddd`
- Eight external sources: use the exact `origin_source_url` revision and commit recorded per row. All repository-derived documents are pinned by the `review_corpus_commit` value.

Both reviewer files contain the same 64 unique questions and pinned origin metadata. They intentionally omit provisional answerability labels, qrels, model scores, retrieval ranks, previous gate decisions, and expected answers. Do not compare or discuss annotations until both are independently complete.

## Required annotation

For every question, fill the following fields:

| Field | Allowed / required content |
|---|---|
| `review_verdict` | `sufficient`, `insufficient`, `conflicting`, or `ambiguous` |
| `reviewer_id` | A stable anonymized reviewer identifier (for example, `reviewer-A`); use one value consistently in the entire worksheet |
| `evidence_source_path` | One or more paths from the frozen 14-document corpus that support the verdict |
| `evidence_locator` | Page, section heading, symbol, paragraph, or another reproducible locator |
| `exact_evidence_quote` | Exact source text that supports the decision; use `---` between separate quotations |
| `rationale` | Why the full question is or is not established by the frozen corpus |
| `confidence` | `high`, `medium`, or `low` |
| `reviewer_notes` | Optional ambiguity, conflict, source-quality, or interpretation notes |
| `review_status` | `reviewed` or `needs_adjudication`; keep `pending` until complete |

### Verdict definitions

- **sufficient:** the complete question, including every requested part, condition, comparison, number, unit, time period, and scope qualifier, can be answered from the frozen corpus.
- **insufficient:** at least one material part is not established by any document in the frozen corpus, and the corpus does not state incompatible answers.
- **conflicting:** two or more passages in the corpus provide materially incompatible information relevant to the requested answer.
- **ambiguous:** the question or corpus evidence admits multiple materially different interpretations and the corpus does not resolve them.

A passage that discusses the same topic or shares keywords is not enough. Do not infer a default from an example, generalize across product versions, or fill gaps using professional knowledge.

For `sufficient`, quote the passages that jointly establish the whole question. For other verdicts, cite the most relevant passages and explain the missing information, contradiction, or ambiguity. Never invent a citation or mark a row reviewed without inspecting the frozen source.

## Independent review and adjudication

1. Give Reviewer 1 only the Reviewer 1 CSV and Reviewer 2 only the Reviewer 2 CSV. Do not show either reviewer the AI qrel audit or the other review.
2. Each reviewer independently inspects all 14 frozen documents as needed and completes all 64 questions.
3. Each reviewer enters their stable `reviewer_id` in each completed row. The two reviewer IDs must be distinct. For multiple source/locator/quote items, separate corresponding values with a line containing `---`.
4. Compare results only after both files are returned. Run `.venv/bin/python -m experiments.retrieval.validate_human_answerability_reviews` to validate the frozen metadata and exact evidence quotes, calculate exact agreement and nominal Cohen's kappa for the four verdicts, and create a third-reviewer adjudication queue.
5. Send every disagreement, every `needs_adjudication` row, and every low-confidence decision to a third reviewer. Preserve original worksheets and record the adjudicated verdict, evidence, reviewer, and rationale in a separate adjudication log.
6. Re-run the source/corpus integrity checks after adjudication. Do not tune or enable the runtime `EvidenceSufficiencyGate` from these 64 retrospective questions alone.

## Limitations and next evaluation requirement

The labels in dataset v4 were originally AI-authored and are not human gold labels. This review is useful quality control, but it is retrospective and limited to eight external question-origin sources. After adjudication, create a larger newly sampled, source-document-held-out test set that was not used during system development. Keep threshold selection, verifier prompt/model selection, and final test evaluation separate. The runtime score gate must remain uncalibrated and fail-closed until the pre-generation verifier and complete pipeline meet an independently defined false-acceptance target on that untouched test set.
