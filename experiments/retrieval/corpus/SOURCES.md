# External evaluation corpus sources

The original four official source documents were downloaded on 2026-12-05. Four additional official documentation sources were downloaded on 2026-12-06. Git-backed sources are pinned to immutable upstream commit SHAs; PostgreSQL uses the `REL_18_7` release commit. License texts are retained under `licenses/`.

| Local file | Original source | Pinned revision | License / attribution |
|---|---|---|---|
| `external/fastapi_dependencies.md` | [FastAPI dependency injection tutorial](https://github.com/fastapi/fastapi/blob/0124309edd2a59c8413716739e267c4f4e6e2d14/docs/en/docs/tutorial/dependencies/index.md) | `fastapi/fastapi@0124309edd2a59c8413716739e267c4f4e6e2d14` | MIT; copyright Sebastián Ramírez; `licenses/FASTAPI-MIT.txt` |
| `external/sentence_transformers_usage.rst` | [Sentence Transformers usage guide](https://github.com/huggingface/sentence-transformers/blob/75fda34bebef88783ed587d4ce773dadd328e013/docs/sentence_transformer/usage/usage.rst) | `huggingface/sentence-transformers@75fda34bebef88783ed587d4ce773dadd328e013` | Apache-2.0; `licenses/SENTENCE-TRANSFORMERS-APACHE-2.0.txt` |
| `external/kubernetes_configmap.md` | [Kubernetes ConfigMaps concept](https://github.com/kubernetes/website/blob/31bcbb60202f8148265e25efcbba08bf9c0596b5/content/en/docs/concepts/configuration/configmap.md) | `kubernetes/website@31bcbb60202f8148265e25efcbba08bf9c0596b5` | CC BY 4.0; attribution: Kubernetes Authors; `licenses/KUBERNETES-DOCS-CC-BY-4.0.txt` |
| `external/qdrant_readme.md` | [Qdrant project README](https://github.com/qdrant/qdrant/blob/0e7061a7ad2e0660ca7507ad154eb2e95e6f51c6/README.md) | `qdrant/qdrant@0e7061a7ad2e0660ca7507ad154eb2e95e6f51c6` | Apache-2.0; copyright Qdrant Solutions GmbH; `licenses/QDRANT-APACHE-2.0.txt` |
| `external/docker_compose_startup_order.md` | [Docker Compose startup and shutdown order](https://github.com/docker/docs/blob/183a94a67c3f632ac8c7ab28efbcd03cccd68c55/content/manuals/compose/how-tos/startup-order.md) | `docker/docs@183a94a67c3f632ac8c7ab28efbcd03cccd68c55` | Apache-2.0; Docker documentation contributors; `licenses/DOCKER-DOCS-APACHE-2.0.txt` |
| `external/opentelemetry_signals.md` | [OpenTelemetry signals](https://github.com/open-telemetry/opentelemetry.io/blob/3145e903e18b197a3187f08d934d498a01bfd96b/content/en/docs/concepts/signals/_index.md) | `open-telemetry/opentelemetry.io@3145e903e18b197a3187f08d934d498a01bfd96b` | CC BY 4.0; attribution: OpenTelemetry Authors; `licenses/OPENTELEMETRY-DOCS-CC-BY-4.0.txt` |
| `external/prometheus_data_model.md` | [Prometheus data model](https://github.com/prometheus/docs/blob/1c30906ed07f1beb509122a13d0f7bdcff2dcbf6/docs/concepts/data_model.md) | `prometheus/docs@1c30906ed07f1beb509122a13d0f7bdcff2dcbf6` | Apache-2.0; Prometheus Authors; `licenses/PROMETHEUS-DOCS-APACHE-2.0.txt` |
| `external/postgresql_indexes.sgml` | [PostgreSQL 18.7 index documentation source](https://github.com/postgres/postgres/blob/f5c41f6681c910b3f69951bf6fb97c6d74605d25/doc/src/sgml/indices.sgml) | `postgres/postgres@f5c41f6681c910b3f69951bf6fb97c6d74605d25` (`REL_18_7`) | PostgreSQL License; PostgreSQL Global Development Group and Regents of the University of California; `licenses/POSTGRESQL-LICENSE.txt` |

## Dataset use and transformations

- Upstream Markdown, reStructuredText, and DocBook SGML source files are retained locally. The PostgreSQL SGML is not indexed as markup: the evaluation loader extracts block-level `title`, `para`, `programlisting`, and `synopsis` content with BeautifulSoup's XML parser, removes inline DocBook tags, and normalizes whitespace before chunking. The original SGML remains unchanged for provenance.
- The evaluation loader applies the repository's conservative text normalization and BGE-token-aware chunking. Derived in-memory representations do not replace the upstream source files.
- Each positive query's evidence label is an exact span from its cited normalized local source. Evidence is checked for unique occurrence and chunk containment before evaluation.
- The 64 external questions and relevance labels in `evaluation_dataset_v4.json` are provisional model-authored qrels, not independent human judgments. `HUMAN_QREL_REVIEWER_1.csv` and `HUMAN_QREL_REVIEWER_2.csv` are separate blinded worksheets: each contains the same pinned source and query but omits provisional labels/evidence to reduce reviewer anchoring. `HUMAN_QREL_REVIEW.csv` is retained as the earlier unblinded audit ledger and is not the primary independent review form.
- Dataset v4 has 14 documents (six repository-derived and eight external), 118 questions (54 development plus 64 external), and 60 positive evidence spans. Each external source has four positive and four corpus-scoped unsupported prompts.

## Two-fold grouped source-document holdout

Fold A calibrates on FastAPI, Sentence Transformers, Docker Compose, and OpenTelemetry; it tests on Kubernetes ConfigMaps, Qdrant, Prometheus, and PostgreSQL. Fold B reverses those groups. Each calibration/test side uses a separate in-memory Qdrant and BM25 index containing the six shared repository-derived documents plus only that fold side's four external source documents. No external source appears in both indexes in the same fold, and every external source is held out exactly once. Each fold has 32 calibration and 32 test prompts (16 answerable and 16 unsupported on each side).

`development` contains the original repository-derived questions and is excluded from threshold calibration. Unanswerable labels only mean the requested fact is not supported by the declared 14-document corpus; they do not establish global absence.

## Human review status

AI_QREL_REVIEW.csv and AI_QREL_REVIEW.md record a separate AI-only source-grounded audit performed at the user's request. It agrees with all 64 provisional labels and validates all 32 positive evidence quotes against normalized source text. This is not human annotation or inter-annotator agreement; the two blinded human worksheets remain untouched and pending.

All 64 rows in each blinded reviewer worksheet remain `pending`. Exact-span validation, the source-scope audit, and model-generated provisional labels do not constitute human relevance review or reviewer agreement. `HUMAN_QREL_REVIEW_GUIDE.md` defines the independent two-reviewer process and adjudication rules. `validate_human_qrels.py` checks reviewer files and compares answerability/grade disagreements. `PROVISIONAL_QREL_AUDIT.md` records a model-only consistency pass and must not be described as human review.
