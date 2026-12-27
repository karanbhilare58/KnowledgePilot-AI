# KnowledgePilot AI

KnowledgePilot AI is a technical knowledge assistant built around a retrieval-augmented generation (RAG) architecture. The project is being developed as a production-oriented learning system, with emphasis on reliable document ingestion, retrieval quality, evidence traceability, evaluation, and operational behavior.

## Project goals

- Ingest technical documents in common formats.
- Retrieve relevant evidence across a document collection.
- Answer questions with source and page references where available.
- Compare information across documents and maintain multi-turn context.
- Abstain when the indexed evidence does not support a reliable answer.
- Evaluate retrieval and answer quality before optimizing for latency or scale.

## Current status

**Module 1 — document ingestion foundation: complete for the agreed 13-task scope.**

Implemented loaders for PDF, DOCX, TXT, and HTML. Each loader produces a shared Pydantic `Document` model. Text normalization preserves technical formatting, and the tokenizer-aware chunker emits provenance-aware `Chunk` records. A BGE embedding adapter and Qdrant vector-store adapter now provide the first dense indexing and search path.

The current embedding baseline is `BAAI/bge-small-en-v1.5` for English technical content. It produces 384-dimensional vectors and has a 512-token maximum sequence length. Model-specific tokenization, dense embedding, Qdrant indexing, citation-ready dense retrieval, an in-process BM25 lexical index, Reciprocal Rank Fusion (RRF) hybrid retrieval, and optional FlashRank/BGE cross-encoder reranking stages are implemented.

**Module 2 — Agentic RAG answer generation: implementation scope complete; production validation and deployment hardening in progress.**

Tasks 01–15 have their planned implementation, tests, and documentation. This includes bounded evidence context, provider integration, strict structured output, a fail-closed retrieval score gate, pre-generation question-to-evidence sufficiency verification, citation-reference validation, post-generation claim-to-evidence verification, bounded query refinement experiments, end-to-end answer evaluation tooling, verified SSE turns, idempotent turn retries, tokenizer-aware conversation retrieval-query budgeting, evidence-gate risk diagnostics, AI source-grounded qrel validation, independent human answerability review validation, remote Qdrant authentication, and OIDC/JWKS cache/endpoint hardening. The JWT verifier now relies on the five-minute JWKS-set TTL rather than PyJWT's non-expiring per-key cache, bounds JWKS request timeouts, and rejects malformed or out-of-range URL ports. Remote Qdrant requires HTTPS and a non-empty API key at runtime; an opt-in live-server integration test verifies that the project's tenant/owner retrieval filters exclude cross-tenant and unscoped legacy records. The new question verifier blocks generation unless every part of the original question is established by cited passages; the existing post-generation claim verifier remains a separate second layer. Two blinded human-review worksheets cover all 64 external v4 questions against the frozen 14-document corpus, but this is a retrospective review rather than an untouched test set. The v2 claim-verifier diagnostic scored 0.973 accuracy / 0.957 macro F1 on 37 project-authored provisional labels; this is not production reliability evidence. Query refinement remains opt-in because its held-out test showed marginal ranking changes alongside a large latency penalty and lower Recall@10. The previous two-fold answer run was quota-contaminated: 25 Groq daily-token quota errors left only 34/64 queries with completed answer/abstention decisions, so a clean end-to-end quality evaluation remains outstanding. Dataset v4 has no canonical natural-language answer keys, and its 64 qrels are AI-audited research labels, not externally verified gold labels. The AI qrel validator currently passes all 64 rows with zero answerability mismatches, zero grade mismatches, and zero mechanical validation issues. The API also adds authenticated raw-body document upload, trusted tenant/owner metadata binding, file signature and DOCX archive checks, bounded byte/page/chunk/extracted-text limits, structured upload audit events, and per-principal API/upload rate limits. Those rate limits are process-local and are not a substitute for a distributed gateway. The evidence gate remains deliberately uncalibrated and fail-closed: the current hybrid diagnostic falsely accepts 19/32 unsupported prompts. Production readiness still requires a real identity-provider configuration, trusted reindexing of existing documents, a remote Qdrant deployment with server-side API-key enforcement and backup/restore controls, HTTPS termination, distributed edge rate limiting, malware scanning where required, durable audit-log retention, and deployment-specific ACL review. Tenant-scoped SQLite conversation storage and verified non-streaming/SSE turns are implemented; protect database volumes and backups, and migrate to shared transactional storage before multi-replica deployment. See `docs/learning-notes/module-02.md`, the Task 05, 06, 12, 13, and 14 learning notes, and `docs/learning-notes/task-15-oidc-jwks-hardening.md`.

**Module 3 — RAG evaluation and quality: implementation complete; AI-reviewed references are available, but remain model-generated labels.** Tasks 16.1–16.7 provide isolated Ragas dependencies, a Groq judge, Faithfulness, Context Precision/Recall, Answer Relevancy/Correctness, unified JSON/Markdown reporting, and offline regression tests. The Golden AI reviewer records exact source quotes, model/prompt provenance, confidence and rationale. AI-reviewed references are not independent human gold truth; report this limitation with every result. The live one-sample smoke checks scored Faithfulness 1.0 and Answer Relevancy 0.9502; both are integration checks, not quality estimates. Ragas and its LangChain/OpenAI transitive dependencies remain outside the production `.venv`; BGE embeddings are provided to Ragas by a local worker using the existing project environment. See `docs/learning-notes/module-03.md`.

**Module 4 — AI security and guardrails: implementation complete; AI-only Golden review is now the active evaluation path, while deployment sign-off remains pending.** The answer service scans user questions, conversation history, retrieved evidence and generated output with deterministic prompt-injection/secret rules, plus an optional NeMo Guardrails 0.25.0 IORails sidecar. NeMo runs in `.venv-guardrails`, checks input/output messages without a second LLM generation call, and fails closed when enabled but unavailable. An optional Presidio PII/DLP worker runs in `.venv-pii`; a per-surface policy engine supports `allow`, `redact`, `block` and `alert` across ingestion, retrieval and generation. PII checks are applied before embedding/indexing, before evidence reaches the model, and before generated claims are returned. Alert outcomes are written as metadata-only events to the local SQLite security audit ledger before indexing or conversation persistence; audit-write failures fail closed. Both integrations are disabled by default and require explicit runtime configuration. The AI-only Golden review covers 32 RAG cases and 12 security cases. Its records carry model/prompt/source-template hashes, source-document hashes, timestamps, confidence, rationales and exact-evidence validation; this GPT-6 session's review was not blind because it had prior exposure to candidate labels. These datasets are AI-generated regression references, not independent gold truth. Representative PII/security evaluation, target-host load/latency testing, centralized multi-replica audit delivery and formal threat-model review remain outstanding. See `docs/learning-notes/module-04.md`.

The repository-level STRIDE threat-model draft is in `docs/security-threat-model.md`. It identifies controls evidenced by code/tests separately from deployment-owned release gates; independent review and risk acceptance remain pending. The deterministic prompt scanner includes selected English, Spanish, French, German, and Portuguese override patterns plus limited Cyrillic/Greek homoglyph normalization; this is not comprehensive multilingual or adaptive-attack protection. Markdown answer rendering treats generated claims and abstention reasons as untrusted text, escaping HTML and active inline Markdown syntax.

## Repository structure

```text
backend/
  api/              # JWT authentication, authorization policy, tenant-scoped API
  conversations/    # Conversation message contracts and SQLite memory store
  ingestion/
    loaders/        # Format-specific document loaders
    chunking/       # Token spans, chunk schema, and overlap-aware splitting
    embedding/      # Sentence Transformers encoder and embedding pipeline
    normalization/  # Conservative text normalization
    schema.py       # Shared Document model
    pipeline.py     # File-type router
  vectorstore/      # Qdrant collection, upsert, and search adapter
  retrieval/        # Dense, BM25, RRF, and hybrid retrieval components
  generation/
    providers/       # Provider protocol and Groq Chat Completions adapter
    prompts.py       # Grounding and untrusted-evidence prompt policy
    parsing.py       # Strict JSON and Pydantic response validation
    schema.py        # Evidence, claim, and answer contracts
    context.py       # Bounded evidence-context construction
    citations.py     # Citation integrity validation and numbered Markdown rendering
    service.py       # Retrieval → evidence gate → LLM → citation + semantic checks
    semantic_verification.py  # Claim-evidence verifier and fail-closed policy
  security/          # Prompt injection, PII/DLP policy and NeMo sidecar clients
data/
  raw/              # Local source documents (git-ignored)
  processed/        # Local processed data (git-ignored)
  qdrant/           # Local Qdrant storage (git-ignored)
experiments/
  chunking/         # Chunk-size experiments
  embedding/        # Dense retrieval experiments
  retrieval/        # Dense vs. BM25 vs. hybrid RRF evaluation
  generation/       # Versioned generation datasets, end-to-end answer evaluator, and out-of-fold reports
  evaluation/ragas/ # Offline Ragas metrics, judge adapters, reference review, and reports
  evaluation/golden/ # Source-pinned Golden Dataset schema, AI reviewer, and audit reports
docs/
  learning-notes/   # Engineering notes and experiments (Modules 01, 02, 03, and 04)
tests/
  unit/ingestion/   # Ingestion and indexing unit tests
  unit/retrieval/   # Retrieval service unit tests
  unit/generation/  # Prompt, provider, parsing, and answer-contract tests
  unit/evaluation/ # Deterministic tests for offline Ragas evaluation tooling
  unit/api/         # JWT, authorization, and API tenant-isolation tests
  unit/security/    # Prompt-injection, PII/DLP, policy and NeMo security tests
requirements.txt
requirements-evaluation.txt
requirements-evaluation.lock.txt
```

## Local setup

Python 3.13 was used for the current development environment. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Select `.venv/bin/python` as the interpreter in VS Code.

Ragas evaluation uses a separate environment and must not be added to the
production runtime dependencies:

```bash
python3 -m venv .venv-eval
.venv-eval/bin/python -m pip install --upgrade pip
.venv-eval/bin/python -m pip install -r requirements-evaluation.lock.txt
```

Use `.venv-eval/bin/python` only for offline Ragas evaluation commands. The
production API continues to run from `.venv/bin/python`.

Module 4 security workers use separate isolated environments. They are not
installed in the production `.venv`:

```bash
python3 -m venv .venv-guardrails
.venv-guardrails/bin/python -m pip install -r requirements-guardrails.lock.txt
.venv-guardrails/bin/python -m pip check

python3 -m venv .venv-pii
.venv-pii/bin/python -m pip install -r requirements-pii.lock.txt
.venv-pii/bin/python -m pip check
```

Both security integrations are off by default. To enable NeMo IORails checks,
set `NEMO_GUARDRAILS_ENABLED=true`. To enable Presidio PII detection and policy
enforcement, set `PII_DLP_ENABLED=true`, configure `PII_DLP_DEFAULT_ACTION`
and the JSON object `PII_DLP_SURFACE_ACTIONS`, then restart the API. The default
PII action is `block`; surface overrides are explicit, for example:

```bash
NEMO_GUARDRAILS_ENABLED=true
PII_DLP_ENABLED=true
PII_DLP_DEFAULT_ACTION=block
PII_DLP_SURFACE_ACTIONS='{"user_input":"redact","conversation_history":"redact","retrieved_context":"redact","generated_output":"redact","document_ingestion":"redact"}'
```

This is a configuration example only, not a universally appropriate privacy
policy. Review each surface's action against the application's data handling,
consent, retention and legal requirements before enabling it. Scanner failures
block the affected operation. See `docs/learning-notes/module-04.md` for the
worker architecture and remaining production gates.

To capture exact evidence passages for completed answers, opt in when running
the existing answer benchmark:

```bash
set -a && . ./.env && set +a
.venv/bin/python -m experiments.generation.run_answer_evaluation \
  --fold-id fold_a --max-queries 4 --fresh \
  --output-json experiments/evaluation/ragas/runs/faithfulness_generation.json \
  --output-md experiments/evaluation/ragas/runs/faithfulness_generation.md \
  --checkpoint-json experiments/evaluation/ragas/runs/faithfulness_generation.checkpoint.json \
  --faithfulness-inputs-jsonl experiments/evaluation/ragas/runs/faithfulness_inputs.jsonl \
  --answer-metrics-inputs-jsonl experiments/evaluation/ragas/runs/answer_metrics_inputs.jsonl
```

Then score only those answered records with Ragas:

```bash
.venv-eval/bin/python -m experiments.evaluation.ragas.run_faithfulness \
  --inputs experiments/evaluation/ragas/runs/faithfulness_inputs.jsonl
```

The export contains retrieved source text and is Git-ignored. Use a new JSONL
path for each fresh benchmark run. Abstentions and pipeline errors are excluded
from Faithfulness rather than being assigned artificial zero scores.

Run Answer Relevancy and the review-gated Answer Correctness metric:

```bash
.venv-eval/bin/python -m experiments.evaluation.ragas.run_answer_metrics \
  --inputs experiments/evaluation/ragas/runs/answer_metrics_inputs.jsonl \
  --output experiments/evaluation/ragas/runs/answer_metrics_scores.json
```

Answer Relevancy uses the existing BGE model through an offline local worker.
Answer Correctness accepts the complete AI-reviewed Golden Dataset. AI-generated references must be labelled as such in evaluation reports and must not be described as independent human gold truth. Pass it with
`--golden-dataset experiments/evaluation/golden/ai_reviewed/golden_rag_quality_v1.test.ai_reviewed.jsonl`.
Neither Ragas nor the embedding worker is part of the production API path.

For Context Precision/Recall and Answer Correctness, create the canonical Golden Dataset review template for all 32 questions in the untouched test split:

```bash
.venv/bin/python -m experiments.evaluation.golden.prepare_golden_dataset --split test
```

Create both pending templates, then run the AI reviewer against the full pinned corpus and security policy:

```bash
.venv/bin/python -m experiments.evaluation.golden.prepare_security_golden
set -a && . ./.env && set +a
.venv/bin/python -m experiments.evaluation.golden.run_ai_review --min-confidence 0.80
```

The reviewer writes AI-reviewed JSONL files under
`experiments/evaluation/golden/ai_reviewed/` and per-case audit reports under
`experiments/evaluation/golden/reviews/ai-review/`. It preserves proposed labels,
checks every RAG evidence quote against the source files, and leaves unresolved
or low-confidence cases pending. The loaders accept AI-reviewed or legacy
human-approved datasets, but AI outputs are explicitly model-generated and are
not independent gold truth. Do not describe Ragas scores based on these labels
as human-validated quality estimates.

Capture actual top-10 hybrid-RRF passages for the complete untouched test split
using the retrieval-only source-holdout benchmark (no Groq generation calls):

```bash
.venv/bin/python -m experiments.retrieval.run_retrieval_evaluation \
  --dataset experiments/retrieval/evaluation_dataset_v4.json \
  --report experiments/evaluation/ragas/runs/context_retrieval_benchmark.md \
  --json experiments/evaluation/ragas/runs/context_retrieval_benchmark.json \
  --context-metrics-inputs-jsonl experiments/evaluation/ragas/runs/context_retrievals_v4_test.jsonl
```

The export includes all test questions, including unanswerable ones, so
retrieval coverage can be checked independently. Context Precision/Recall are
computed only for the 16 AI-reviewed answerable test references. These are
model-generated references, not independent human gold truth; retain that
provenance in any reported metrics. Score the retrieval export with:

```bash
.venv-eval/bin/python -m experiments.evaluation.ragas.run_context_metrics \
  --golden-dataset experiments/evaluation/golden/ai_reviewed/golden_rag_quality_v1.test.ai_reviewed.jsonl \
  --retrieved-contexts experiments/evaluation/ragas/runs/context_retrievals_v4_test.jsonl
```

The scoring command rejects pending or stale references and accepts only the
test split. Source-text exports and reports remain local and git-ignored.

## Authenticated API and tenant isolation

The API is exposed through `backend.api`. It provides `GET /health`, `POST /v1/search`, and authenticated document upload at `POST /v1/documents`. Protected routes require an OIDC access token signed by a key published at the configured JWKS URL. The verifier checks the fixed algorithm allow-list, signature, issuer, audience, expiry, issued-at, subject, and `tenant_id` claims. Missing configuration does not disable authentication.

The `.env.example` values for `AUTH_JWKS_URL`, `AUTH_ISSUER`, and `AUTH_AUDIENCE` are placeholders. Replace them with values from your identity provider before starting the API. Search requires `documents:read`; upload additionally requires `documents:write`. The optional `documents:read:any` scope allows reading all documents inside the caller's tenant. Without that elevated scope, the caller can retrieve only documents whose `owner_id` matches the verified token subject.

JWKS requests use a 5-second timeout by default, configurable from 1–30 seconds with `AUTH_JWKS_TIMEOUT_SECONDS`. The JWKS document cache expires after 300 seconds; the non-expiring per-key cache is disabled. Unknown-key refreshes are rate-limited by a 30-second cooldown. Publish new signing keys before using them and overlap old/new keys during rotation; do not reuse a `kid` for changed key material. See the [OIDC/JWKS hardening note](docs/learning-notes/task-15-oidc-jwks-hardening.md) for details.

The public search request accepts only `query`, `top_k`, and `file_types`. It rejects client-supplied `tenant_id`, `owner_id`, and `document_ids`. The API derives tenant and owner filters from the verified principal and passes them through dense, BM25, hybrid, refinement, and reranking requests. Tenant and owner metadata are stored at the top level of each Qdrant payload and on each chunk so the filters are applied at retrieval time, not merely after results are returned.

`POST /v1/documents` accepts a raw document body (not multipart form data), an `X-Filename` header, and a matching `Content-Type`. It requires the `documents:write` scope. The server validates supported formats (PDF, DOCX, TXT, HTML), checks file signatures/encoding and DOCX archive limits, enforces byte/page/chunk/extracted-text limits, parses into a private temporary directory, removes temporary source paths from metadata, then assigns tenant and owner values from the verified JWT before normalization, chunking, embedding, and Qdrant upsert. The response contains the generated document ID and indexed chunk count. The server never trusts ownership metadata inside the file.

Example:

```bash
curl --fail-with-body -X POST http://127.0.0.1:8000/v1/documents \\
  -H "Authorization: Bearer $ACCESS_TOKEN" \\
  -H "X-Filename: engineering-handbook.pdf" \\
  -H "Content-Type: application/pdf" \
  --data-binary @engineering-handbook.pdf
```

`DOCUMENT_MAX_UPLOAD_BYTES`, `DOCUMENT_MAX_PAGES`, `DOCUMENT_MAX_CHUNKS`, `DOCUMENT_MAX_EXTRACTED_CHARACTERS`, and `DOCUMENT_UPLOADS_PER_HOUR` configure upload bounds. `API_REQUESTS_PER_MINUTE` configures the authenticated per-principal API limit. Both rate limiters are in-process; multiple workers/replicas do not share counters. Enforce distributed limits at the reverse proxy/API gateway for deployment.

**Existing-index migration:** chunks indexed before tenant/owner metadata was introduced have null ownership fields. They intentionally do not match a tenant-scoped search. Re-ingest and re-index those documents with trusted ownership metadata before enabling the API against that collection. Do not infer ownership from filenames or user-supplied metadata.

After configuring `.env` and ensuring the configured Qdrant collection exists and contains tenant-scoped chunks, start the API from the repository root. The runtime allows plain HTTP to loopback Qdrant for local development; remote Qdrant endpoints must use HTTPS and must not embed credentials or query-string secrets in the URL:

```bash
set -a && source .env && set +a
.venv/bin/uvicorn backend.api.asgi:app --host 127.0.0.1 --port 8000
```

The default environment-backed runtime uses dense retrieval and wires the authenticated upload service to the same encoder and Qdrant store. A deployment with a persistent lexical index can use `create_app(...)` and inject its hybrid retriever with the same `JWTAuthenticator` and `TenantOwnerDocumentPolicy`. Document loaders run in a Bubblewrap namespace sandbox as UID/GID 65534 with all capabilities dropped, no network namespace access, read-only runtime/code mounts, no application-root or `.env` mount, and bounded CPU, memory, process count, file descriptors, output size, tmpfs, and wall-clock time. Uploads fail closed if Bubblewrap is unavailable. This is Linux OS-level isolation, not a VM, and it shares the host kernel; the configuration does not add a custom seccomp syscall filter. Host patching and optional malware scanning remain deployment responsibilities. Upload success/rejection/failure events are sent to the application logger without document contents. These logs need a durable, access-controlled sink and retention policy in production. The API's in-process limits are not distributed controls. Put the service behind HTTPS and a gateway with distributed rate limits, request-size limits, a durable audit sink, and a deployment-specific security review before exposing it publicly.

Install Bubblewrap on Ubuntu/Debian with `sudo apt-get install bubblewrap`. Parser limits can be tuned with `DOCUMENT_PARSER_TIMEOUT_SECONDS`, `DOCUMENT_PARSER_MEMORY_MB`, `DOCUMENT_PARSER_CPU_SECONDS`, and `DOCUMENT_PARSER_MAX_OUTPUT_BYTES`; defaults are 30 seconds wall-clock, 1,536 MiB address space, 25 CPU seconds, and 32 MiB parser output. The worker also caps open file descriptors at 32 and processes at 16. API responses also receive `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, and `Cache-Control: no-store`. For a single-host HTTPS gateway example, see [`docs/production-deployment.md`](docs/production-deployment.md) and [`deploy/knowledgepilot.nginx.conf.example`](deploy/knowledgepilot.nginx.conf.example). The template includes TLS termination, IP-based limits, upload bounds, HSTS, and unbuffered SSE forwarding. It is not a substitute for centralized rate limiting across multiple gateway hosts, durable audit storage, or a target-environment security review.

## Tenant-scoped conversation memory

Conversation memory is stored in SQLite by `backend.conversations.SQLiteConversationStore`. The environment-backed API runtime opens `CONVERSATION_DB_PATH` (default `data/conversations.sqlite3`), enables WAL mode and foreign-key cascades, and restricts the database file to owner read/write permissions where the filesystem supports POSIX modes. The SQLite file and its sidecar files are git-ignored. Protect the database volume and backups as private conversation data; the store does not encrypt message content at rest.

The API derives tenant and owner identity from the verified JWT for every operation. Conversation IDs are identifiers, not credentials: each storage query also checks both `tenant_id` and `owner_id`. Required scopes are separate from document search:

| Endpoint | Required scope | Purpose |
|---|---|---|
| `POST /v1/documents` | `documents:write` | Validate, tenant-scope, chunk, embed, and index an upload |
| `POST /v1/conversations` | `conversations:write` | Create a conversation |
| `GET /v1/conversations` | `conversations:read` | List the caller's conversations |
| `GET /v1/conversations/{id}` | `conversations:read` | Read bounded history |
| `POST /v1/conversations/{id}/turns` | `conversations:read` + `conversations:write` + `documents:read` | Generate and persist one complete turn |
| `POST /v1/conversations/{id}/turns/stream` | `conversations:read` + `conversations:write` + `documents:read` | Stream safe progress and emit one verified, persisted turn over SSE |
| `DELETE /v1/conversations/{id}` | `conversations:delete` | Hard-delete the conversation and its messages |

The environment-backed runtime configures answer generation only when `GROQ_API_KEY` is set; without it, `/turns` returns `503`. `GROQ_MODEL` selects the answer model and `GROQ_VERIFIER_MODEL` optionally selects a separate verifier model. The production evidence gate remains deliberately uncalibrated and fail-closed: with the current default configuration, `/turns` stores an abstention and does not call either model. Do not enable a threshold just to make the endpoint return answers; calibrate and evaluate it on representative held-out data first.

Create a conversation with `{"title":"RAG design"}`. Submit a turn to `/v1/conversations/{id}/turns` with `{"question":"Explain hybrid retrieval"}`. The request accepts no tenant, owner, message-role, or history fields. The API loads the caller's stored history and sends it as untrusted context for resolving follow-up references. It also includes a bounded recent-history excerpt in the retrieval query, while keeping the current question separate in the generation prompt. Stored history is never accepted as factual evidence; final claims must still pass the evidence gate, citation validation, and semantic verification.

Default limits are 90 days since the most recently appended message, 100 active conversations per owner, 200 messages per conversation, 8,000 characters per message, and a returned history window of at most 20 messages and 16,000 message characters. The expiry timestamp slides forward when a message is appended, not when a conversation is merely viewed or listed. Expired conversations are purged at startup and during storage operations, with message deletion enforced by a foreign-key cascade. History selection keeps the newest complete messages and never truncates message text mid-message; `history_truncated` indicates that older messages were omitted.

Override these settings in `.env` with `CONVERSATION_RETENTION_DAYS`, `CONVERSATION_MAX_PER_OWNER`, `CONVERSATION_MAX_MESSAGES`, `CONVERSATION_MAX_MESSAGE_CHARACTERS`, `CONVERSATION_HISTORY_MAX_MESSAGES`, and `CONVERSATION_HISTORY_MAX_CHARACTERS`. Keep the history character budget at least as large as the maximum individual message size. SQLite is a single-host persistence choice for this project stage; replace it with a transactional shared database such as PostgreSQL before running multiple application replicas or placing the database on a network filesystem.

The `/v1/conversations/{id}/turns` endpoint runs the non-streaming multi-turn path. The `/v1/conversations/{id}/turns/stream` endpoint returns server-sent events (`text/event-stream`) for retrieval/generation progress and terminal status. It does **not** forward unvalidated model token deltas: the provider's structured response is buffered, parsed, citation-checked, and semantically verified before the final answer is included in `turn.completed`. The user/assistant pair is persisted atomically before that completion event. Provider/verifier failures, malformed or incomplete provider streams, client disconnects, and stale conversation writes do not persist a partial pair. A deliberate evidence-gate abstention is a valid persisted assistant turn. Both endpoints require `conversations:read`, `conversations:write`, and the same `documents:read` authorization policy as `/v1/search`; the stream route reports failures after response start as generic `turn.error` events. The default gate remains uncalibrated and fail-closed, so the environment-backed runtime currently emits progress metadata followed by abstention without calling the answer or verifier providers. `/v1/search` remains retrieval-only.

Both turn endpoints accept an optional `Idempotency-Key` header (1–128 visible ASCII characters). The key is scoped to the authenticated conversation owner and bound to a SHA-256 fingerprint of the normalized question, `top_k`, and file-type filters. The first request reserves the key for up to 15 minutes before generation. A simultaneous retry with the same key receives `409` rather than starting duplicate model work; reusing the key with different request parameters also returns `409`. Once the message pair commits, the original messages and response metadata are cached atomically. A later matching retry returns the same result (`200` plus `Idempotency-Replayed: true` for the JSON endpoint, or `turn.replayed` followed by `turn.completed` for SSE) without another model call. Failed generation and client disconnect release a reservation where possible; expired leases are reclaimed and stale claim tokens cannot commit. Expired reservation records are also cleaned during ordinary store operations.

API retrieval queries are bounded by both characters and the active dense embedding model's tokenizer limit. The budget includes the model's query instruction and tokenizer special tokens. Conversation turns add recent complete history messages only while the fully formatted query fits; the current question is never truncated. A `/v1/search` query or conversation question that alone exceeds the embedding limit is rejected with `422` before embedding or retrieval. Retrievers that do not expose a tokenizer budget retain the character-only fallback.

## Ingestion, normalization, and chunking example

```python
from backend.ingestion.pipeline import ingest_document
from backend.ingestion.normalization import normalize_document
from backend.ingestion.chunking import chunk_document

documents = ingest_document("data/raw/technical-guide.pdf")
chunks = [
    chunk
    for document in documents
    for chunk in chunk_document(normalize_document(document))
]
```

The generic chunker defaults to 400 units with 60 units of overlap. For embedding, use `encoder.tokenizer` so those units are actual BGE subword tokens rather than regex approximations.

## Chunking experiment

Run the reproducible size/overlap experiment from the repository root:

```bash
python -m experiments.chunking.run_benchmark
```

The script writes a Markdown report and raw JSON results under `experiments/chunking/`. Its fixed corpus combines implementation files with a longer technical-guide fixture. The benchmark is a small BM25 lexical sanity-check, not a semantic retrieval evaluation.

## Embeddings and Qdrant

The current baseline uses `BAAI/bge-small-en-v1.5` through Sentence Transformers. Document passages are embedded without a prefix; short search queries use BGE's retrieval instruction. Embeddings are L2-normalized, and the encoder rejects text that exceeds the model's maximum sequence length rather than silently truncating it.

Install the dependencies with `pip install -r requirements.txt`. The requirements file selects the official CPU-only PyTorch wheel for this Ubuntu development environment.

Run the dense retrieval experiment with Qdrant's in-memory mode:

```bash
python -m experiments.embedding.run_dense_retrieval
python -m experiments.retrieval.run_hybrid_benchmark
python -m experiments.retrieval.run_retrieval_evaluation
python -m experiments.retrieval.run_retrieval_evaluation --dataset experiments/retrieval/evaluation_dataset_v3.json --report experiments/retrieval/evaluation_v3_results.md --json experiments/retrieval/evaluation_v3_results.json
python -m experiments.retrieval.run_reranking_benchmark
```

To use a local Qdrant server instead:

```bash
cp .env.example .env
mkdir -p data/qdrant
docker run -d --name knowledgepilot-qdrant --restart unless-stopped \
  -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  -v "$PWD/data/qdrant:/qdrant/storage" qdrant/qdrant:v1.20.3
set -a && source .env && set +a
python -m experiments.embedding.run_dense_retrieval
```

The service binds to localhost only and persists data under the ignored `data/qdrant/` directory. Stop it with `docker stop knowledgepilot-qdrant` and resume it with `docker start knowledgepilot-qdrant`. The dense experiment writes its report and raw metrics under `experiments/embedding/`.

The initial six-document, nine-query smoke run indexed 15 chunks and achieved Hit@5 of 0.556 (MRR@5 0.233). This validates the integration path, not production relevance; the corpus and evaluation set are intentionally small.

## Hybrid retrieval: BM25 + dense + RRF

The retrieval package has three independent parts:

- `DenseRetriever` uses BGE query embeddings and Qdrant cosine similarity.
- `BM25Retriever` uses an in-process Okapi BM25 inverted index over the same provenance-aware `Chunk` records. It case-folds lexical terms while retaining technical identifiers, applies document/file-type filters, and omits zero-overlap results. The index is built once and searches only query-term postings rather than scanning every chunk for each request.
- `HybridRetriever` requests up to 10 candidates from each branch by default and combines the ranked lists with Reciprocal Rank Fusion (RRF). RRF uses rank positions, not raw cosine and BM25 scores. The resulting `RetrievalHit.score_type` is `rrf`; dense and lexical scores are labeled `cosine` and `bm25` respectively. `candidate_k` remains configurable.

The current BM25 implementation is a learning and evaluation baseline: its inverted statistics live in process memory and are built from a supplied chunk collection. It is not a persistent, horizontally shared lexical index. For a larger deployment, move lexical retrieval to a persistent search backend or Qdrant sparse vectors and keep the lexical index synchronized with document indexing and deletion. Do not rebuild the full in-memory BM25 index per request.

### Low-latency query path

The dense query embedding is the largest measured stage on the current local CPU, so repeated-question workloads can wrap the encoder with the bounded LRU cache:

```python
from backend.ingestion.embedding import (
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
)
from backend.retrieval import (
    BM25Retriever,
    CachedQueryEncoder,
    DenseRetriever,
    HybridRetriever,
)

base_encoder = SentenceTransformerEncoder(
    query_instruction=DEFAULT_QUERY_INSTRUCTION,
)
query_encoder = CachedQueryEncoder(base_encoder, max_entries=256)
dense = DenseRetriever(query_encoder, vector_store)
bm25 = BM25Retriever(chunks)  # Build once when the index is loaded, not per query.
hybrid = HybridRetriever(dense, bm25, candidate_k=10)
```

`CachedQueryEncoder` caches only query vectors, not document results. It uses a bounded process-local LRU, keeps SHA-256 keys instead of raw query strings, and never writes to disk. Each request still runs Qdrant search and server-side authorization filters. It helps repeated queries; a new unique query still needs an embedding. Keep the cache disabled or reduce its capacity when the application should not retain query-derived vectors in process memory.

Run the latency and candidate-depth experiment:

```bash
python -m experiments.retrieval.run_latency_benchmark
python -m experiments.retrieval.run_bm25_scaling_benchmark
```

On the current six-document, 15-chunk local corpus, warm Hybrid-RRF averaged about 15.4 ms per query. BGE query embedding accounted for about 14.2 ms, Qdrant for 0.91 ms, BM25 for 0.15 ms, and the RRF/orchestration residual for 0.06 ms. Repeated-query caching reduced the measured mean to about 0.90 ms after warm-up (uncached comparison: about 15.56 ms). Candidate depth 10 retained the same measured Hit@K and MRR as depth 20; depth 5 slightly reduced MRR. Therefore the default hybrid candidate depth is now 10, pending a larger evaluation set.

The synthetic BM25 scaling experiment verified identical top-five results against a full-scan reference while measuring approximately 24.1x, 42.4x, and 50.3x lower median query time at 1,000, 5,000, and 15,000 chunks respectively. The index has a one-time build and memory cost. These measurements are local diagnostics, not production latency guarantees; they do not include a remote Qdrant network hop, concurrent load, API overhead, or cold model startup.

### Expanded retrieval evaluation

The versioned query set is `experiments/retrieval/evaluation_dataset_v2.json`. It contains 54 manually authored questions over the six fixed source files: 26 answerable questions and 28 unanswerable questions, including two multi-evidence questions that require separate source chunks. Query types include exact identifiers, paraphrases, conceptual questions, multi-evidence questions, and unanswerable prompts. Each answerable query has one or more exact source-text spans with a relevance grade from 1 to 3. The evaluator verifies every span against normalized source text and ensures that separate gold labels for one question do not collapse into the same retrieval chunk. An unanswerable label means the fact is absent from these six evaluation files, not that it cannot exist in another document or deployment record.

Run the expanded comparison:

```bash
python -m experiments.retrieval.run_retrieval_evaluation
```

The evaluation compares dense-only, BM25-only, and Hybrid-RRF using the same BGE-tokenized 15 chunks, 54 query labels, top-10 result depth, and 10 candidates per hybrid branch. It reports Hit@K, Precision@K, Recall@K, graded nDCG@K, MRR@10, warm CPU latency, and top-result score distributions. Relevance metrics are macro-averaged over 26 answerable queries; the 28 unanswerable prompts are reported separately rather than being treated as normal relevance queries.

Latest local results:

| Method | Hit@5 | Recall@10 | nDCG@10 | MRR@10 | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.885 | 1.000 | 0.775 | 0.712 | 16.20 ms | 17.51 ms |
| BM25 | 0.731 | 0.788 | 0.612 | 0.567 | 0.11 ms | 0.13 ms |
| Hybrid RRF | 0.808 | 0.923 | 0.682 | 0.621 | 16.84 ms | 19.69 ms |

On this expanded set, dense retrieval has the best measured overall evidence coverage and ranking metrics. BM25 is substantially faster but retrieves less gold evidence. Hybrid-RRF improves over BM25 on overall Recall@10 and nDCG@10, but does not outperform dense retrieval. Do not infer that dense is universally superior: this is still a small development corpus with six documents and 54 manually authored questions. The timings are one warm local rerun and can vary with CPU load; they are not production SLOs. The report and raw per-query results are `experiments/retrieval/evaluation_v2_results.md` and `evaluation_v2_results.json`.

All 28 unanswerable questions still receive nearest-neighbor candidates from dense and hybrid retrieval; BM25 also returns candidates for all 28. That is expected: retrieval ranks available passages; it does not decide whether evidence is sufficient. The top-score diagnostic shows overlapping answerable and unanswerable score ranges for all three methods. Its best same-sample thresholds achieve balanced accuracy of 0.887 for dense, 0.890 for BM25, and 0.581 for hybrid, but these are optimistic in-sample figures, not validated operating points. The report records the method-specific cutoffs and score ranges. A separate calibration split and untouched test set are required before deploying any threshold.

### Evidence sufficiency and abstention gate

`backend/retrieval/evidence_gate.py` provides a low-overhead, per-score-type top-result threshold gate. It distinguishes `sufficient`, `insufficient`, and `uncalibrated` decisions. The default configuration has no thresholds, so it fails closed and blocks answer generation until an independently validated cutoff is supplied. Cosine, BM25, RRF, and reranker scores must have separate thresholds because their scales are not comparable. The gate is a fast first-stage filter, not proof that retrieved passages entail an answer; a later generation stage must still verify every claim against cited evidence.

```python
from backend.retrieval import EvidenceSufficiencyGate

# No default cutoff is assumed before proper calibration.
gate = EvidenceSufficiencyGate()
decision = gate.evaluate(retrieval_response)
if not decision.can_generate_answer:
    # Return an explicit "not supported by the indexed documents" response.
    ...
```

Do not copy the exploratory in-sample cutoffs from dataset v2.1 into production. That 54-query set is repository-derived, contains only six documents and 15 chunks, and has no independent calibration/test split. Dataset v3 adds external documents and a separate source-level holdout, but its small test still does not justify a production threshold.

### Independent technical-document corpus and held-out threshold check

Dataset v3 is `experiments/retrieval/evaluation_dataset_v3.json`. It combines the original 54 repository-derived development prompts with four official external documents: FastAPI dependency injection, Sentence Transformers usage, Kubernetes ConfigMaps, and the Qdrant project README. Source URLs, pinned Git revisions, attribution, licenses, and retained license texts are listed in `experiments/retrieval/corpus/SOURCES.md`.

The combined corpus has 10 documents and 51 BGE-tokenized chunks. Its 86 questions include 54 repository-derived development prompts and 32 external prompts (16 answerable, 16 unsupported). Threshold calibration now uses **two-fold grouped source-document holdout**. Fold A calibrates on FastAPI and Sentence Transformers, then tests on Kubernetes and Qdrant; Fold B reverses those groups. Each fold builds physically separate in-memory indexes containing the six shared development documents plus only that fold side's two external documents. Every external source is held out once, and no source appears in both indexes in the same fold. Each held-out fold has 16 questions (8 answerable, 8 unsupported).

Run the external evaluation and write separate v3 outputs:

```bash
python -m experiments.retrieval.run_retrieval_evaluation \
  --dataset experiments/retrieval/evaluation_dataset_v3.json \
  --report experiments/retrieval/evaluation_v3_results.md \
  --json experiments/retrieval/evaluation_v3_results.json
```

Dataset v3 baseline retrieval comparison (all answerable development, calibration, and test prompts):

| Method | Hit@5 | Recall@10 | nDCG@10 | MRR@10 | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.929 | 0.976 | 0.762 | 0.698 | 47.68 ms | 83.02 ms |
| BM25 | 0.857 | 0.869 | 0.745 | 0.712 | 0.30 ms | 0.48 ms |
| Hybrid RRF | 0.905 | 0.952 | 0.770 | 0.719 | 44.34 ms | 69.81 ms |

Latency is measured after warm-up on a local CPU with in-memory Qdrant. It excludes model startup, remote database/network time, API serialization, concurrency, and queueing; these are not production SLOs.

The two-fold out-of-fold answerability results (each external query is tested once, using a threshold learned from the other source group) are:

| Method | Answerable accepted | Unsupported rejected | False abstention | False acceptance | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Dense / cosine | 62.5% | 75.0% | 37.5% | 25.0% | 0.688 |
| BM25 | 87.5% | 75.0% | 12.5% | 25.0% | 0.812 |
| Hybrid / RRF | 87.5% | 50.0% | 12.5% | 50.0% | 0.688 |

BM25 is the strongest of these small out-of-fold results: it accepted 14/16 answerable prompts and rejected 12/16 unsupported prompts. It also has much lower measured local latency than dense or hybrid retrieval. However, four of 16 unsupported questions still pass its threshold, each fold uses a different cutoff, and the entire external qrel set contains only 16 positive and 16 negative prompts. This does not establish a production operating point or a universal cutoff. The fold-by-fold thresholds and results are in `experiments/retrieval/evaluation_v3_results.md`.

Dataset v3 originally contained 32 external prompts. Its versioned labels remain in `evaluation_dataset_v3.json`; the current reviewer worksheet was expanded under dataset v4 and now contains 64 external prompts. All current review statuses remain pending. The labels are **model-authored provisional qrels, not human judgments**; `experiments/retrieval/corpus/PROVISIONAL_QREL_AUDIT.md` documents a model-only source/evidence check. The runtime gate remains uncalibrated by default.


### Dataset v4 — expanded official technical corpus

Dataset v4 is `experiments/retrieval/evaluation_dataset_v4.json`. It adds four more official sources to the original four: Docker Compose startup/shutdown order, OpenTelemetry signals, the Prometheus data model, and PostgreSQL 18.7 indexes. Exact upstream commits, license texts, attribution, and the PostgreSQL DocBook extraction method are recorded in `experiments/retrieval/corpus/SOURCES.md`.

The expanded benchmark contains **14 documents, 97 chunks, 118 questions, and 60 positive evidence spans**. The 54 original repository-derived questions remain development-only. The 64 external prompts are balanced: 32 answerable and 32 unsupported (four positive and four negative prompts per external document).

The two-fold grouped source holdout now has four external source documents on each side. Fold A calibrates on FastAPI, Sentence Transformers, Docker Compose, and OpenTelemetry; it tests on Kubernetes, Qdrant, Prometheus, and PostgreSQL. Fold B reverses those groups. Every fold-side index includes the six shared repository documents plus only its four assigned external documents. The opposite external source group is excluded from that index. Each fold has 32 calibration and 32 test questions (16 positive and 16 negative on each side), and every external source is held out exactly once.

Run dataset v4 with:

```bash
.venv/bin/python -m experiments.retrieval.run_retrieval_evaluation \
  --dataset experiments/retrieval/evaluation_dataset_v4.json \
  --report experiments/retrieval/evaluation_v4_results.md \
  --json experiments/retrieval/evaluation_v4_results.json
```

Full-corpus retrieval and warm local latency results (macro-averaged over all 58 answerable prompts):

| Method | Hit@5 | Recall@10 | nDCG@10 | MRR@10 | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.948 | 0.966 | 0.799 | 0.748 | 26.23 ms | 30.06 ms |
| BM25 | 0.879 | 0.888 | 0.796 | 0.772 | 0.35 ms | 0.51 ms |
| Hybrid RRF | 0.897 | 0.966 | 0.811 | 0.769 | 27.08 ms | 30.81 ms |

BM25 remains dramatically faster on this local CPU test. Dense and hybrid retrieve more gold evidence at Recall@10, while hybrid has the highest nDCG@10 in this run. These are small-corpus, warm in-memory measurements—not production latency or quality guarantees.

The grouped out-of-fold answerability results aggregate all 64 external questions; each source's questions are tested once using a threshold calibrated on the other four sources:

| Method | Answerable accepted | Unsupported rejected | False abstention | False acceptance | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Dense / cosine | 65.6% | 78.1% | 34.4% | 21.9% | 0.719 |
| BM25 | 71.9% | 84.4% | 28.1% | 15.6% | 0.781 |
| Hybrid / RRF | 93.8% | 40.6% | 6.2% | 59.4% | 0.672 |

BM25 has the best measured balance and lowest false-acceptance rate in this provisional evaluation, but it still accepts 5 of 32 unsupported prompts and rejects 9 of 32 answerable prompts. Hybrid accepts 30 of 32 answerable prompts but also accepts 19 of 32 unsupported prompts. Dense rejects 25 of 32 unsupported prompts but falsely abstains on 11 of 32 answerable prompts. There is no universally safe operating point here; each fold has a different cutoff, so the aggregate is a grouped cross-validation diagnostic, not one production threshold.

The project uses an **AI-only source-grounded qrel audit** as its validation path; independent human annotation is not a project requirement. The two blinded reviewer worksheets are retained as optional legacy research artefacts, are not used by the active validation path, and may remain pending. The earlier human-review scripts are not a completion gate.


### AI source-grounded qrel audit

The AI source audit covers all 64 v4 external questions: 32 supported and 32 unsupported on their declared pinned source; all 32 positive evidence quotations resolve in normalized source text, and all 64 judgments match the current dataset labels. The row-level output is `experiments/retrieval/corpus/AI_QREL_REVIEW.csv`; the report is `experiments/retrieval/corpus/AI_QREL_REVIEW.md`.

Run the active validation path:

```bash
.venv/bin/python -m experiments.retrieval.validate_ai_qrel_review
```

The validator checks complete row coverage, pinned source metadata, label/grade consistency, exact evidence spans, audit attribution, and label disagreements. It exits non-zero on any disagreement or validation issue. This is an AI source-grounded audit, not independent human agreement or an externally verified gold standard. The runtime `EvidenceSufficiencyGate` remains unconfigured because the current small corpus still exhibits an unacceptable false-acceptance rate; AI qrel validation alone is not sufficient to justify a production threshold.

Run the controlled comparison:

```bash
python -m experiments.retrieval.run_hybrid_benchmark
```

This experiment uses the same six source documents, 15 BGE-tokenized chunks, and nine labeled questions for Dense-only, BM25-only, and Hybrid-RRF. The latest local run is recorded in `experiments/retrieval/hybrid_results.md` and `hybrid_results.json`. It produced Hit@5 of 0.556 for all three methods; MRR@5 was 0.233 for dense, 0.417 for BM25, and 0.343 for hybrid. On this tiny corpus, hybrid improves ranking over dense but does not beat BM25. Treat the figures as an integration comparison, not a production benchmark.

## Cross-encoder reranking

Reranking is an optional second-stage step after candidate retrieval. `RerankingRetriever` accepts any retriever that follows the shared request/response contract (for example, `HybridRetriever`), requests a bounded candidate pool, scores each `(query, passage)` pair through a cross-encoder, and returns the highest-scoring passages. Two interchangeable scorer adapters are available: `FlashRankReranker` for lightweight ONNX CPU models, and `BGEReranker` for `BAAI/bge-reranker-base` using the existing PyTorch/Transformers stack. FlashRank's `ms-marco-MiniLM-L-12-v2` is a larger and more precise baseline than its smaller `ms-marco-TinyBERT-L-2-v2` model; BGE is a substantially larger cross-encoder.

```python
from backend.retrieval import (
    FlashRankReranker,
    RerankingRetriever,
    RetrievalRequest,
)

# `hybrid` is the configured HybridRetriever from the earlier example.
cross_encoder = FlashRankReranker(
    model_name="ms-marco-MiniLM-L-12-v2",
    max_length=512,
)
reranked_retriever = RerankingRetriever(
    base_retriever=hybrid,
    reranker=cross_encoder,
    candidate_k=20,
)
request = RetrievalRequest(
    query="How does the service refresh an expired access token?",
    top_k=5,
    document_ids=authorized_document_ids,
)
response = reranked_retriever.retrieve(request)
```

Install the pinned CPU-friendly dependency with `pip install -r requirements.txt`. FlashRank/ONNX Runtime loads its model when `FlashRankReranker` is constructed; the first use downloads the model into its cache. `max_length` is the combined query/passage input length, not a guarantee that every passage is fully read. Choose it based on real tokenized query/passage sizes: a value that is too large increases inference time, while a value that is too small can truncate relevant passage content.

The reranker replaces `RetrievalHit.score` with its own model score and sets `score_type="reranker"`; that score is not a probability and must not be compared directly with cosine, BM25, or RRF scores. `retrieval_score` preserves the pre-reranking value for debugging. Reranking increases latency because every candidate is scored against the query, so keep the candidate pool bounded.

For the BGE cross-encoder, use the same `RerankingRetriever` with the BGE scorer:

```python
from backend.retrieval import BGEReranker, RerankingRetriever

cross_encoder = BGEReranker(
    model_name="BAAI/bge-reranker-base",
    device="cpu",
    batch_size=8,
    max_length=512,
)
reranked_retriever = RerankingRetriever(hybrid, cross_encoder, candidate_k=20)
```

The BGE adapter loads `AutoTokenizer` and `AutoModelForSequenceClassification`, batches query/passage pairs, and returns raw relevance logits. It does not require the separate `FlagEmbedding` package; it uses the Transformers and PyTorch dependencies already installed for the embedding stack.

Run the before/after experiment:

```bash
python -m experiments.retrieval.run_reranking_benchmark
# Optional smaller CPU reranker:
RERANKER_MODEL_NAME=ms-marco-TinyBERT-L-2-v2 \
  python -m experiments.retrieval.run_reranking_benchmark
# BGE cross-encoder alternative:
RERANKER_BACKEND=bge RERANKER_DEVICE=cpu BGE_RERANKER_BATCH_SIZE=8 \
  python -m experiments.retrieval.run_reranking_benchmark
```

Set `RERANKER_MODEL_NAME` to select a FlashRank model. Set `RERANKER_BACKEND=bge` to use `BGEReranker`; `RERANKER_MODEL_NAME` then defaults to `BAAI/bge-reranker-base`. Each run saves a backend/model-specific Markdown and JSON report under `experiments/retrieval/`.

On the current six-document, nine-query smoke set, no reranker improved every metric. Hybrid RRF had MRR@5 0.343 and Hit@5 0.556. MiniLM-L-12 produced MRR@5 0.269 and Hit@5 0.556 at about 1,876 ms mean query latency. TinyBERT-L-2 produced MRR@5 0.241 and Hit@5 0.444 at about 82 ms. BGE reranker-base improved Hit@1 to 0.333 and MRR@5 to 0.389, but reduced Hit@5 to 0.444 and took about 8,701 ms mean query latency. These tiny-sample results mean reranking stays optional and is not selected as the default production path. Expand the technical evaluation set before adopting a reranker. The per-model reports are under `experiments/retrieval/` and use the `reranking_results_{backend}_{model}.md` naming pattern.

## Dense retrieval service

`backend/retrieval/` provides a dense retrieval service that connects the query encoder to Qdrant and converts raw vector results into validated, citation-ready `RetrievalHit` records. It returns evidence only; LLM answer generation is deliberately a separate stage.

```python
from backend.ingestion.embedding import (
    DEFAULT_QUERY_INSTRUCTION,
    SentenceTransformerEncoder,
)
from backend.retrieval import DenseRetriever, RetrievalRequest

encoder = SentenceTransformerEncoder(
    query_instruction=DEFAULT_QUERY_INSTRUCTION,
)
retriever = DenseRetriever(encoder, vector_store)  # configured QdrantVectorStore

# The API/service layer must obtain this allow-list from authorization logic.
request = RetrievalRequest(
    query="How does the service refresh an expired access token?",
    top_k=5,
    document_ids=authorized_document_ids,
)
response = retriever.retrieve(request)
for hit in response.results:
    print(hit.rank, hit.citation, hit.score, hit.text)
```

The service supports document-ID and file-type filters, top-k limits, and an optional Qdrant score cutoff. An explicit empty filter list returns no results (fail closed). `document_ids=None` means unrestricted at the retrieval layer; production API code must pass a server-derived per-user/per-tenant allow-list and must never trust document IDs supplied directly by the client as proof of access. Qdrant similarity scores are ranking signals, not calibrated relevance probabilities; tune cutoffs on labeled evaluation queries.

## Retrieval roadmap

The next retrieval improvements are intentionally separate experiments:

1. **AI-audited and broader evaluation:** maintain the source-grounded AI qrel audit, add more technical manuals and source families, and repeat grouped document-holdout evaluation on a larger corpus.
2. **Persistent lexical indexing:** replace the in-process BM25 prototype with a persistent search backend or Qdrant sparse vectors, then verify update/deletion synchronization.
3. **Deployed latency tests:** profile remote Qdrant, API serialization, concurrency, cache hit rate, and p95/p99 behavior before setting an SLA.
4. **Answerability/abstention:** keep the runtime gate unconfigured until a larger, representative, untouched document-level test set demonstrates an acceptable false-acceptance/false-abstention trade-off.
5. **Reranker suitability:** reconsider cross-encoders only after the larger evaluation corpus proves quality gains worth the added latency.

Keeping these stages separate makes it possible to measure whether each one improves retrieval quality enough to justify its latency and operational cost.

## Quality checks

```bash
python -m pip check
python -m pytest -v
ruff check backend tests experiments
python -m compileall backend tests experiments
python -m experiments.chunking.run_benchmark
python -m experiments.embedding.run_dense_retrieval
python -m experiments.retrieval.run_hybrid_benchmark
python -m experiments.retrieval.run_retrieval_evaluation
python -m experiments.retrieval.run_reranking_benchmark
python -m experiments.retrieval.run_latency_benchmark
python -m experiments.retrieval.run_bm25_scaling_benchmark
```

## Design boundaries

The ingestion layer is intentionally independent of LangChain, LangGraph, embedding providers, and vector databases. Its responsibility is to turn supported source files into validated, format-neutral document records. Chunking, indexing, retrieval, orchestration, and answer generation will be added as separate stages so each can be tested and evaluated independently.

## Known limitations

- PDF extraction currently handles text-based PDFs; scanned pages need OCR.
- DOCX extraction currently reads paragraphs, not tables, headers, or footers.
- TXT and HTML loaders currently assume UTF-8 input.
- Empty pages or documents may be skipped.
- Authorization, tenant isolation, upload limits, and hostile-file defenses must be implemented at the API boundary before accepting untrusted uploads in a deployed service.

## Development approach

Build a modular monolith first, preserve source metadata through every transformation, and measure quality before introducing infrastructure complexity. See `docs/learning-notes/module-01.md` for the current ingestion design and verification notes.
