# External evaluation corpus sources

The following official upstream documents were downloaded on 2026-12-05 and pinned to the exact repository revisions below. The downloaded source files are stored under `external/`; license texts are retained under `licenses/`.

| Local file | Original source | Pinned revision | License / attribution |
|---|---|---|---|
| `external/fastapi_dependencies.md` | [FastAPI dependency injection tutorial](https://github.com/fastapi/fastapi/blob/0124309edd2a59c8413716739e267c4f4e6e2d14/docs/en/docs/tutorial/dependencies/index.md) | `fastapi/fastapi@0124309edd2a59c8413716739e267c4f4e6e2d14` | MIT; copyright Sebastián Ramírez; see `licenses/FASTAPI-MIT.txt` |
| `external/sentence_transformers_usage.rst` | [Sentence Transformers usage guide](https://github.com/huggingface/sentence-transformers/blob/75fda34bebef88783ed587d4ce773dadd328e013/docs/sentence_transformer/usage/usage.rst) | `huggingface/sentence-transformers@75fda34bebef88783ed587d4ce773dadd328e013` | Apache-2.0; see `licenses/SENTENCE-TRANSFORMERS-APACHE-2.0.txt` |
| `external/kubernetes_configmap.md` | [Kubernetes ConfigMaps concept](https://github.com/kubernetes/website/blob/31bcbb60202f8148265e25efcbba08bf9c0596b5/content/en/docs/concepts/configuration/configmap.md) | `kubernetes/website@31bcbb60202f8148265e25efcbba08bf9c0596b5` | CC BY 4.0; attribution: Kubernetes Authors; see `licenses/KUBERNETES-DOCS-CC-BY-4.0.txt` |
| `external/qdrant_readme.md` | [Qdrant project README](https://github.com/qdrant/qdrant/blob/0e7061a7ad2e0660ca7507ad154eb2e95e6f51c6/README.md) | `qdrant/qdrant@0e7061a7ad2e0660ca7507ad154eb2e95e6f51c6` | Apache-2.0; copyright Qdrant Solutions GmbH; see `licenses/QDRANT-APACHE-2.0.txt` |

## Dataset use and modifications

- The source files are retained as upstream Markdown or reStructuredText, without rewriting their substantive documentation text.
- The evaluation loader applies the repository's existing conservative text normalization and token-aware chunking. Those derived in-memory representations are not replacements for the upstream source files.
- Each query's evidence string is an exact span from its cited local source file. Evidence spans are resolved and verified against normalized text before indexing.
- The questions and relevance labels were authored for this benchmark from the cited documents. They are **provisional model-authored qrels**, not independent human judgments. They must receive human review before being used as authoritative production labels.
- `HUMAN_QREL_REVIEW.csv` contains the 32 external prompts and blank reviewer fields. Suggested `reviewer_answerability` values are `supported`, `unsupported`, or `partial`; reviewers should replace the provisional evidence/grade where needed and set `review_status` to `reviewed` only after checking the source document.
- `calibration` and `test` define Fold A of a **two-fold grouped source-document holdout**. Fold A calibrates on FastAPI and Sentence Transformers and tests on Kubernetes ConfigMaps and Qdrant; Fold B reverses those groups. Each fold builds separate indexes containing the six shared development documents plus only that side's two external documents. Each external source is tested once out of fold; only four external documents are available, so this remains an initial transfer experiment.
- `development` contains the original repository-derived dataset and is excluded from calibration and held-out threshold evaluation.
- `HUMAN_QREL_REVIEW.csv` records Fold A in `split` and the reversed assignment in `fold_b_split`. All 32 rows remain pending. Automated source-span and split checks do not constitute human relevance review.
- `PROVISIONAL_QREL_AUDIT.md` records an additional model-only consistency audit. It is explicitly not a substitute for the independent review worksheet.

These labels only establish support or absence within this declared evaluation corpus. An unanswerable label does not establish that a fact is absent from every version, deployment, or external source.
