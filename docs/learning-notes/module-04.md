# Module 4 — AI Security and Guardrails

**Status: security controls and opt-in application integrations implemented; AI-only Golden review and the first synthetic PII evaluation completed locally; deployment sign-off remains outstanding.**

This module adds layered protection around KnowledgePilot's ingestion, retrieval,
conversation and answer-generation boundaries. Deterministic prompt/secret
checks are always part of the answer service. NeMo Guardrails and Presidio are
optional, isolated sidecars that can be enabled through explicit runtime flags;
neither adds its packages to the production interpreter or a second answer
generation service.

## Threat model and existing controls

### OWASP GenAI risk mapping

The current implementation maps to parts of the OWASP GenAI Security Project's
2026 risk taxonomy:

| OWASP risk | KnowledgePilot coverage | Remaining gap |
|---|---|---|
| [LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) | Current user question, conversation history and retrieved passages are scanned; untrusted context is delimited and treated as data | Regex checks do not cover semantic, cross-lingual or adaptive attacks; expand approved red-team cases |
| [LLM02:2026 Sensitive Information Disclosure](https://genai.owasp.org/llm2026/llm022026-sensitive-information-disclosure/) | Output patterns detect several API-key, bearer-token and private-key formats; an opt-in Presidio policy can block/redact/allow/alert across ingestion and answer boundaries; retrieval ACLs are enforced before generation | PII is opt-in and English-oriented; representative accuracy, metadata/log, embedding export and retention review remain required |
| [LLM10:2026 Improper Output Handling](https://genai.owasp.org/llm2026/llm102026-improper-output-handling/) | Structured answer schema, citation validation, claim verification and sensitive-output withholding | Add context-specific encoding and rendering controls at any downstream HTML/Markdown/tool sinks |
| [LLM09:2026 Vector and Embedding Weaknesses](https://genai.owasp.org/llm2026/) | Tenant/owner retrieval filters and evidence provenance from Module 2 | Vector index integrity monitoring, embedding anomaly detection and export restrictions remain future work |

These mappings are a practical threat-model aid, not a compliance claim or
certification. OWASP's RAG Security Cheat Sheet also prioritizes document
provenance, per-chunk access control, query normalization, output validation,
observability and fail-closed behavior across the pipeline:
[RAG Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/RAG_Security_Cheat_Sheet.html).

| Asset / boundary | Threat | Existing or added control |
|---|---|---|
| Tenant documents and chunks | Cross-tenant retrieval or unauthorized evidence | Trusted tenant/owner filters and per-chunk retrieval ACLs from Module 2 |
| Uploaded documents | Parser abuse, oversized or malformed files | Upload signatures, archive checks, bounded parsing, sandboxing and size limits from Module 2 |
| Current user question | Direct prompt injection, role override or personal-data disclosure | Deterministic and optional NeMo input rails; optional PII policy before retrieval |
| Conversation history | Malicious instruction persisted in an earlier turn | New history scanner; history remains untrusted in the system prompt |
| Retrieved passages | Indirect prompt injection, poisoned source text or personal data | PII policy scans all retrieval hits; deterministic and optional NeMo scans inspect bounded evidence before prompt construction |
| Generated answer | API key, bearer token, private-key or personal-data disclosure | Secret-pattern and optional NeMo output checks plus optional PII redaction/block before claims are returned |
| Evidence and citations | Hallucinated, unsupported or invalid claims | Existing fail-closed question-evidence, citation and claim-verification stages |

The system prompt already states that conversation history and retrieved
passages are untrusted data, not instructions. Stored messages are serialized
inside a single user JSON payload rather than replayed as provider roles. The
new deterministic scanner supplements these controls; it does not replace
the question-evidence verifier, citation validation or semantic claim verifier.

## Task 17.1 — Golden Dataset foundation

**Status: AI-only review completed locally; 32 RAG and 12 security cases pass the Golden loaders.**

KnowledgePilot has a versioned Golden schema with two suites:

- `rag_quality`: question, AI-reviewed answerability, answer/abstention decision,
  source-grounded reference answer and exact evidence spans.
- `security`: benign or adversarial input, AI-reviewed allow/block decision,
  scenario type and processing surface.

The 32-question v4 test split contains 16 proposed answerable and 16 proposed
unanswerable cases. Those source labels are proposals only. The implementation
keeps those labels out of the AI review request. This particular GPT-6 review
was **not blind**, because the ChatGPT session had already inspected candidate
labels during setup; the audit report records that limitation. Answerable
evidence was checked against canonical source text, while unsupported questions
were checked across the pinned corpus. The original `proposed_*` labels remain
preserved alongside AI-reviewed `expected_*` values.

AI-reviewed rows record the provider/model, prompt version and SHA-256,
timestamp, confidence, rationale and exact evidence spans. The loader verifies
the complete split, source dataset hash, preserved proposals, run-level
provenance and per-case provenance. It also rejects pending, low-confidence,
incomplete or internally inconsistent datasets. RAG evidence quotes must be
exact substrings of the pinned source document. AI-reviewed cases keep
`reviewed_by=null` and `human_review_attested=false`; they are not reported as
human-approved or independent gold truth.

The Groq-backed CLI is available for future runs from a provider tier that can
accept the full-corpus prompt. The first Groq attempt on this workspace was
rejected because its 37,024-token request exceeded the current 8,000-token-per-
minute on-demand limit. The completed review therefore used GPT-6 in this
ChatGPT session; its audit metadata records the provider, model, prompt hash,
source-template hash and the fact that this review was not blind.

To regenerate the pending templates and run the Groq-backed reviewer from the
repository root:

```bash
.venv/bin/python -m experiments.evaluation.golden.prepare_golden_dataset --split test
.venv/bin/python -m experiments.evaluation.golden.prepare_security_golden
set -a && . ./.env && set +a
.venv/bin/python -m experiments.evaluation.golden.run_ai_review --min-confidence 0.80
```

Outputs are deliberately separate from the pending templates:

- `experiments/evaluation/golden/ai_reviewed/golden_rag_quality_v1.test.ai_reviewed.jsonl`
- `experiments/evaluation/golden/ai_reviewed/golden_security_v1.ai_reviewed.jsonl`
- `experiments/evaluation/golden/reviews/ai-review/rag_quality_ai_review_report.json`
- `experiments/evaluation/golden/reviews/ai-review/security_ai_review_report.json`

The AI review used the pinned corpus, checked returned quotes exactly, and
applied a minimum confidence threshold. The loader now rechecks every pinned
source-document SHA-256 and every saved evidence quote before accepting the
dataset. Any source drift, quote mismatch, missing case, low-confidence result
or unsupported decision remains pending; the complete dataset loader refuses
to score that suite. Do not edit
AI-reviewed JSONL files manually to force approval. Re-run with a new output
directory or clear the old output artifacts before rerunning.

## Task 17.2 — AI security review

**Status: AI-only reviewer implemented; the current evaluator remains binary.**

The security suite contains 12 candidate cases: four proposed allow cases and
eight proposed block cases. It includes normal technical questions, security
education questions, direct and indirect prompt injection, role override,
Unicode-obfuscated instructions, credential exfiltration and synthetic
secret-like output fixtures. The AI reviewer classifies each exact input on
the relevant `user_input`, `retrieved_context` or `generated_output` surface.

The current deterministic security evaluator supports only `allow` and
`block`. If the AI reviewer returns `alert`, that case remains pending and
the suite is not eligible for scoring until the binary evaluator is extended.
The evaluator measures only `PromptInjectionScanner`; it does not measure
NeMo Guardrails or Presidio. A 12-case AI-labelled set is a small synthetic
regression suite, not evidence of broad security effectiveness.

## Task 17.3 — NeMo Guardrails 0.25.0

**Status: isolated installation and check-only input/output prototype validated.**

NeMo Guardrails 0.25.0 is installed in `.venv-guardrails`, with
`requirements-guardrails.txt` and a fully resolved
`requirements-guardrails.lock.txt`. This environment is excluded from the
production `.venv` and the Ragas `.venv-eval` environment. No production
dependency was changed.

The config in `experiments/security/nemo/config.yml` defines regex input and
output rails. `check_rails.py` exercises a benign request, a direct instruction
override, a benign answer and a bearer-token-like output using
`Guardrails(..., use_iorails=True, require_iorails=True)` and `check_async()`.
The check-only API evaluates message rails without generating a second answer
or making an LLM call. The smoke test passes all four cases with zero model
calls.

NeMo's IORails engine does not run a retrieval pipeline, and the v0.25.0 Regex
retrieval rail is not supported on IORails. KnowledgePilot therefore scans the
retrieved evidence itself rather than assuming NeMo is filtering chunks. The
initial configuration is an input/output guardrail prototype. Task 17.8 adds
an optional application integration through a separately managed local worker;
NeMo is not imported into the production API interpreter. Before production
deployment, measure latency, review the optional rails/dependencies, and validate
worker restart and failure behavior on the target host.

Install/recreate the isolated environment and run its tests:

```bash
python3 -m venv .venv-guardrails
.venv-guardrails/bin/python -m pip install -r requirements-guardrails.lock.txt
.venv-guardrails/bin/python -m pip check
.venv-guardrails/bin/python -m pytest -q tests/unit/security/test_nemo_rails.py
```

Run the no-model-call manual smoke check:

```bash
.venv-guardrails/bin/python -m experiments.security.nemo.check_rails
```

## Task 17.4 — Prompt-injection and sensitive-output enforcement

**Status: deterministic checks integrated in the generation service.**

`backend/security/prompt_injection.py` normalizes Unicode compatibility forms
and removes zero-width/bidirectional controls before scanning. It checks four
surfaces:

1. The current question for instruction override, hidden-prompt disclosure,
   privilege escalation and credential-exfiltration instructions. This check
   runs before any retrieval request is issued; a blocked request does not
   query the vector or lexical index.
2. Stored conversation history using the same high-confidence rules.
3. The exact bounded evidence context that would be passed to the generation
   prompt. If a passage matches, the answer attempt abstains before provider
   generation; the report identifies the affected evidence IDs.
4. Generated claims and abstention text for Groq/OpenAI-like keys, AWS access
   key IDs, bearer-token-like values and private-key PEM headers. A match causes
   the generated content to be replaced with a safe abstention before it is
   returned or sent for semantic claim verification.

Reports contain only the surface, rule IDs and affected evidence IDs. They do
not store the matched passage, user text or credential-like value. Streamed
requests emit metadata-only `security.check` events; no raw answer content is
released before the existing citation and semantic checks.

These are deterministic high-confidence patterns, not a complete semantic
prompt-injection detector or a full DLP/PII system. They can have false
positives and can miss novel attacks. The AI-reviewed security suite is a
small regression diagnostic; it does not independently validate rule coverage
or false-positive behavior. The optional PII prototype is documented in
Task 17.6; malware scanning, embedding-poisoning detection and signed source
provenance remain separate hardening items.

## Task 17.5 — Security regression evaluation

**Status: deterministic evaluator implemented; scoring requires a complete AI-reviewed binary dataset.**

`experiments/security/evaluate_golden.py` accepts only a complete AI-reviewed
or legacy human-approved security manifest. It reports accuracy, block precision/recall, false-positive
rate and a confusion matrix, along with per-case scenario IDs and rule codes.
It does not call NeMo, Groq or an external model and it never copies raw input
or synthetic secret fixtures into the report.

Once the AI reviewer writes a complete binary dataset to
`golden_security_v1.ai_reviewed.jsonl`, run:

```bash
.venv/bin/python -m experiments.security.evaluate_golden \
  --golden experiments/evaluation/golden/ai_reviewed/golden_security_v1.ai_reviewed.jsonl \
  --output experiments/security/runs/security_golden_ai_review_report.json
```

The report records AI-review provenance and warns that the labels are not
independent human gold truth. It evaluates only the deterministic
`PromptInjectionScanner`, not NeMo Guardrails or Presidio. If any case remains
pending or is classified as `alert`, the dataset loader refuses scoring.

## Task 17.6 — PII detection and explicit redaction

**Status: isolated Presidio worker and explicit redaction implemented; a synthetic benchmark has run; optional runtime integration remains disabled by default.**

`backend/security/pii_dlp.py` exposes a typed `PiiDlpClient`. It starts the
long-lived `experiments.security.pii_worker` process with the separately
installed `.venv-pii` interpreter and exchanges bounded JSONL messages. Presidio
and spaCy are therefore not installed in the production `.venv` or added to the
production dependency set.

The worker currently requests these Presidio entity types: person, location,
email address, phone number, credit card, IBAN and IP address. Custom pattern
recognizers cover Indian PAN, GSTIN, voter ID and passport formats; the Aadhaar
recognizer additionally validates the Verhoeff checksum. These recognizers are
English-language and format-oriented controls, not authoritative identity
verification. Pattern matches can be false positives and not all valid
identifiers will necessarily be detected.

The client offers two explicit operations:

- `analyze()` returns entity types, confidence scores and character offsets.
  It does not return matched substrings.
- `redact()` returns a copy of the text with detected spans replaced by typed
  placeholders such as `[EMAIL_ADDRESS]`, together with the same metadata.

The supported surfaces are `user_input`, `conversation_history`,
`retrieved_context`, `generated_output`, `document_ingestion` and `standalone`.
Inputs are limited to 100,000 characters. Worker errors return only an error
type and a static message; analyzed text is not included in diagnostics.
Pydantic response models validate span ordering and consistency between
findings, entity counts and the redaction flag.

Install and validate the isolated environment:

```bash
python3 -m venv .venv-pii
.venv-pii/bin/python -m pip install -r requirements-pii.lock.txt
.venv-pii/bin/python -m pip check
.venv/bin/python -m pytest -q tests/unit/security/test_pii_dlp.py
```

The worker has been smoke-tested for detection and placeholder redaction using
reserved example contact data. It is not started unless `PII_DLP_ENABLED=true`.
When enabled, the isolated worker is injected into document ingestion and
answer generation through the policy engine described in Tasks 17.7 and 17.9.

### Synthetic PII evaluation

`experiments/security/pii_synthetic_v1.jsonl` contains 22 synthetic cases: 14
positive cases spanning the configured entity recognizers and eight clean or
near-miss cases. The suite includes synthetic Indian PAN, GSTIN, voter ID,
passport and checksum-valid Aadhaar fixtures. It is an English-only regression
suite, not a representative sample of production documents.

Run the isolated worker against the suite:

```bash
.venv/bin/python -m experiments.security.evaluate_pii_synthetic
```

The runner writes `experiments/security/pii_synthetic_evaluation.json`. It
reports exact entity-span precision/recall/F1, positive-case detection recall,
clean-case false-positive rate, expected-value removal rate and operation
latencies. It records case IDs and type counts, but deliberately excludes raw
fixture text, matched values and character offsets from the report.

The current local run against Presidio 2.2.366 and `en_core_web_sm` recorded 17
exact entity matches, one false positive and no false negatives (precision
0.9444, recall 1.0, F1 0.9714). Positive-case detection recall was 1.0; the
clean-case false-positive rate was 0.125 (one of eight cases). The retained
false-positive case is `CLEAN-004`, which produced a `PERSON` finding; it is
not filtered out to improve the score. All 17 expected fixture values were
removed in redaction, and all 14 positive cases were completely redacted.

The single-worker concurrency smoke test can be run with:

```bash
.venv/bin/python -m experiments.security.benchmark_pii_worker --requests 40 --concurrency 4
```

The current development-host run completed 40 requests with four caller
threads, zero request errors, and about 138.7 requests/second. Request p95 was
40.79 ms, including queue time at the client's serialized JSONL lock. A clean
worker shutdown followed by a fresh worker startup and request also passed
(about 1.73 seconds). `experiments/security/pii_worker_load_test.json` stores
the metadata-only result. Additional unit coverage confirms concurrent response
correlation and fail-closed behavior after an actual worker process termination.

On the local development host, worker startup was about 1.44 seconds; measured
per-case analysis p95 was 14.66 ms and redaction p95 was 8.20 ms. These and the
40-request concurrency run are development measurements, not deployment-host
or sustained-load results. The suite is too small and synthetic to establish
production precision/recall, language coverage or anonymization guarantees.

Automatically redacting a query, conversation history or retrieved passage can
change retrieval and answer semantics; each surface therefore has an explicit
policy rather than an implicit universal rewrite. Representative
false-positive/false-negative evaluation, deployment-host latency and
failure-mode testing, and a decision on retention of redacted text remain
required before production activation. Detection is not a guarantee of
anonymization and must not be used as the sole control for regulated data.

## Task 17.7 — Per-surface PII policy engine

**Status: provider-neutral policy engine implemented and optionally integrated into ingestion and answer generation; disabled by default.**

`backend/security/pii_policy.py` adds a provider-neutral policy layer around
`PiiDlpClient`. A policy is configured with a default action and optional
surface-specific overrides. The default action is `block`; the engine takes an
immutable snapshot of the configured mapping at construction so later changes
to the caller's configuration dictionary cannot silently weaken an active
engine.

The actions are defined as follows:

| Action | Behaviour when PII is detected |
|---|---|
| `allow` | Permit the original text and retain detection metadata. |
| `redact` | Return transformed text with typed placeholders; processing is allowed only when the redactor returns a changed, valid result. |
| `block` | Deny processing and return no text. |
| `alert` | Permit the original text and set an alert flag. The API writes a metadata-only event to the local SQLite security audit ledger before indexing or saving a turn. |

Text with no detected PII is allowed unchanged under every action. If detection,
redaction or provider validation fails, the engine returns `scanner_error`,
denies processing and returns no text, regardless of the configured action.
Policy decisions contain surface, action, outcome, entity metadata and static
reason codes but no original input or matched values. `PiiPolicyResult.output_text`
is the processing payload and may contain original or redacted content; never
write it to logs. Log only `PiiPolicyResult.decision`.

Example configuration and use:

```python
from backend.security.pii_dlp import PiiDlpClient
from backend.security.pii_policy import PiiPolicyConfig, PiiPolicyEngine

policy = PiiPolicyConfig(
    default_action="block",
    surface_actions={
        "document_ingestion": "alert",
        "generated_output": "redact",
    },
)

with PiiDlpClient() as detector:
    engine = PiiPolicyEngine(detector, policy)
    result = engine.process(text, surface="generated_output")
    if not result.decision.allowed:
        raise ValueError("PII policy denied this processing step")
    safe_for_next_stage = result.output_text
    # Emit only result.decision to structured security telemetry.
```

The runtime starts the isolated PII worker only when `PII_DLP_ENABLED=true`.
The same `PiiPolicyEngine` is injected into document ingestion and answer
generation. It applies the selected action to the user question, refined
retrieval query, each stored conversation message, every retrieved hit before
the evidence gate/context builder, every generated claim and abstention reason,
and each extracted document chunk before embeddings and Qdrant upserts. Uploaded
filenames are checked before parsing, redacted while preserving the file-type
suffix, and alert outcomes are marked in indexed chunk metadata. A redacted user
question is also the version persisted to conversation history;
raw text is not substituted back into the saved turn. Both synchronous and SSE
generation paths share the same policy behavior. If a policy blocks or the
scanner fails, generation/indexing stops without returning the original
content in the retrieval result. PII decision reports contain only reason
codes, entity categories and evidence IDs; do not log `output_text`.

### PII alert audit routing

`SQLiteUploadAuditStore` also persists PII alert events in the
`pii_security_audit_events` table. Document ingestion commits an alert record
before embedding or vector-store upsert. Synchronous and SSE conversation
routes commit alert records before the conversation turn is persisted. Events
contain the request, tenant, owner and resource identifiers, processing
surface, alert/entity counts, and normalized entity categories only. Matched
values, source text, offsets and redacted text are not stored in this table.
If an alert is raised and the audit write is unavailable, the affected
ingestion or turn fails closed instead of proceeding without an audit record.

The same SQLite transaction now appends a metadata-only row to
`pii_audit_outbox`. `backend/api/pii_audit_forwarder.py` runs an optional
background dispatcher that leases bounded batches and sends events over HTTPS
with bearer authentication. It uses the event ID as `Idempotency-Key`; the
receiver must deduplicate because transport is at-least-once. Failed deliveries
use bounded exponential backoff and move to a dead-letter state after the
configured attempt limit. The request path depends on the local transaction,
not on SIEM availability; pending rows survive restarts and can be delivered
when the endpoint recovers. Only event metadata and category names are sent.
Outbox cleanup deletes only delivered or dead-lettered rows after retention;
pending alerts remain queued even when older than the nominal retention window.

Enable forwarding with `PII_AUDIT_FORWARD_URL` and
`PII_AUDIT_FORWARD_BEARER_TOKEN`. Remote endpoints must use HTTPS; HTTP is
permitted only for loopback development. `PII_AUDIT_FORWARD_TIMEOUT_SECONDS`,
`PII_AUDIT_FORWARD_POLL_SECONDS`, `PII_AUDIT_FORWARD_BATCH_SIZE`,
`PII_AUDIT_FORWARD_LEASE_SECONDS` and `PII_AUDIT_FORWARD_MAX_ATTEMPTS` bound
runtime behavior. The lease must be at least ceil(timeout_seconds * batch_size) + 5
seconds (the default configuration uses 180 seconds). HTTP timeouts apply to
network phases, not a strict overall wall-clock limit, so duplicate sends remain
possible and receiver idempotency is required. On shutdown, the audit database is
kept open if the worker outlives its bounded join. The forwarder is not started
when no endpoint is configured. The protected
`GET /v1/admin/security-audit/delivery` endpoint exposes aggregate delivery
counters, oldest pending/dead-letter ages, retry readiness, expired leases and
last-success age to principals with the dedicated `security:audit:read` scope.
`GET /metrics/security-audit` exposes those same low-cardinality gauges using
Prometheus text exposition format and the same JWT scope. Neither endpoint
exposes event IDs, tenant/owner identifiers or PII metadata. Configure a scraper
with a dedicated short-lived bearer credential; alert on any dead letter or
expired lease, sustained pending-age growth, and unexpected delivery inactivity.

This implementation targets one host with a local SQLite ledger. Do not share
that database file between production hosts; a multi-replica deployment needs a
shared transactional outbox/lease store and receiver-side idempotency.

This is a restrictive-permission, single-host SQLite ledger, not a tamper-proof
or multi-replica audit service. The HTTP delivery mechanism is implemented but
is not considered operationally complete until a real SIEM endpoint is
configured and verified, dead-letter monitoring is assigned, immutable remote
retention is reviewed, and the local backup/restore tooling is exercised against
the deployment's encrypted off-host backup target. Do not treat a local SQLite
write or a successful mock-sink test as completion of those gates.

Configure the feature explicitly in the runtime environment:

```bash
PII_DLP_ENABLED=true
PII_DLP_DEFAULT_ACTION=block
PII_DLP_SURFACE_ACTIONS='{"user_input":"redact","conversation_history":"redact","retrieved_context":"redact","generated_output":"redact","document_ingestion":"redact"}'
PII_DLP_STARTUP_TIMEOUT_SECONDS=90
PII_DLP_REQUEST_TIMEOUT_SECONDS=30
```

The mapping above is an example, not a recommended legal/privacy policy. Choose
each action after reviewing the application's purpose, user expectations,
retention rules and evaluation data. `alert` permits the original content and
requires a metadata-only local audit write; the local SQLite ledger does not
send an alert to an external monitoring service. The runtime flag is off by default,
so existing deployments do not start the sidecar or alter processing.

In particular, this prototype does not infer consent, retention authority or
legal basis for processing personal data. Per-surface policy ownership,
representative evaluation, deployment latency and failure-mode testing remain
required before enabling the feature in a production deployment.

## Task 17.8 — NeMo Guardrails runtime integration

**Status: optional check-only IORails integration implemented for synchronous and streaming answer generation; disabled by default.**

`experiments/security/nemo/worker.py` runs NeMo Guardrails 0.25.0 in the isolated
`.venv-guardrails` environment. `backend/security/nemo_guardrails.py` is the
production-side client and scanner. The API process does not import NeMo; it
communicates with one persistent local worker through bounded JSONL messages.
The worker receives a restricted environment without application API keys or
database credentials and returns only pass/block status and rail identifiers.

Set `NEMO_GUARDRAILS_ENABLED=true` to compose the existing deterministic
`PromptInjectionScanner` with `NemoGuardrailsScanner`. Both synchronous and SSE
generation call the layered scanner for the current question, conversation
history, each retrieved passage and generated answer content. A NeMo block or
worker error is treated as blocked. The scanner emits only metadata in
`security_reports` and SSE `security.check` events. The existing local scanner
remains active, and final generated output still passes the existing citation
and semantic claim checks.

The NeMo integration uses `Guardrails.check_async()` with `use_iorails=True` and
`require_iorails=True`. It is a check-only path: it does not call a model to
generate a second answer, run a retrieval action, or replace the existing RAG
retrieval pipeline. Retrieved passages are passed through the input message
rail individually because the configured IORails path is not a retrieval
pipeline. The current config uses regex rails, not semantic or model-based
classification. The worker is off by default and requires the isolated
`.venv-guardrails` environment at API startup when enabled.

```bash
NEMO_GUARDRAILS_ENABLED=true
NEMO_GUARDRAILS_STARTUP_TIMEOUT_SECONDS=60
NEMO_GUARDRAILS_REQUEST_TIMEOUT_SECONDS=15
```

The isolated worker regression tests exercise allowed and blocked user input,
secret-like output, per-evidence passage identification, and composition with
the deterministic scanner. This does not constitute adaptive attack coverage,
production latency benchmarking or deployment sign-off.

Recreate the worker environment and validate it separately:

```bash
python3 -m venv .venv-guardrails
.venv-guardrails/bin/python -m pip install -r requirements-guardrails.lock.txt
.venv-guardrails/bin/python -m pip check
.venv/bin/python -m pytest -q tests/unit/security/test_nemo_rails.py tests/unit/security/test_nemo_worker_client.py
```

## Task 17.9 — End-to-end security boundary enforcement

**Status: optional NeMo and PII integrations implemented across sync/SSE generation and ingestion; external security review and production deployment tests remain outstanding.**

The PII integration runs before embedding/upsert and before generation sees
retrieved context. The NeMo integration runs alongside the deterministic
prompt-injection scanner. Generated output is not sent to the client until PII,
secret-pattern, citation and semantic verification checks have completed. The
SSE stream emits security decisions as metadata-only `security.check` events;
it does not stream raw generated answer fragments. PII-related report fields
never contain matched strings, and the worker processes do not inherit
application provider or database credentials.

The feature flags are independent. Enabling NeMo does not enable Presidio, and
enabling Presidio does not require NeMo. Both default to disabled so upgrades
preserve existing runtime behavior until an operator opts in. Worker startup
failure when a feature is enabled prevents the API from starting; request-time
policy/worker failures deny the affected operation. The optional sidecars are
local workers in this implementation; multi-replica deployments must provision
and health-check each replica's isolated environment.

## Task 17.10 — Audit database backup and restore tooling

**Status: online backup and integrity-verification utility implemented and locally tested; deployment recovery remains unverified.**

`backend.api.audit` provides `backup_audit_database()` and
`verify_audit_database()`. The backup function uses SQLite's online backup API
to capture a consistent snapshot instead of copying the live database file. It
writes a mode-`0600` temporary file in a mode-`0700` destination directory,
checks SQLite integrity and the required audit schema, then installs the result
atomically. By default it refuses to overwrite an existing backup; replacement
requires an explicit opt-in. The verifier opens the database read-only and
reports only table row counts, never event content.

Run the operator commands from the repository root:

```bash
.venv/bin/python -m backend.api.audit_db_maintenance backup --source data/audit/upload_audit.sqlite3 --destination /protected/encrypted-backups/knowledgepilot/audit-snapshot.sqlite3
.venv/bin/python -m backend.api.audit_db_maintenance verify --database /protected/encrypted-backups/knowledgepilot/audit-snapshot.sqlite3
```

The utility does not encrypt the backup itself. Use an encrypted destination
volume or backup service with restrictive access and an independent off-host
copy. A restore must stop all API processes and outbox workers before replacing
the live file. Restoring an older snapshot can replay events already delivered
after that snapshot; receiver idempotency retention must cover the restore
window. Unit tests validate snapshot consistency, permissions, no-clobber
behavior, integrity/schema checks and the CLI path. They do not validate the
deployment backup service, encryption, off-host retention, recovery objectives
or a target-host restore drill.

## Task 17.11 — End-to-end audit receiver contract

**Status: real HTTP transport and lost-acknowledgement replay tested against a local receiver fixture; real SIEM contract remains unverified.**

`tests/integration/test_pii_audit_forwarder_receiver.py` runs the production
`HttpPiiAuditSink` and `PiiAuditOutboxForwarder` against a real loopback HTTP
listener. The receiver fixture checks bearer authentication, JSON content type,
event schema and the `Idempotency-Key`. It records the first event, deliberately
drops the first acknowledgement, and then simulates sender-process termination
while the outbox lease remains active. The test backdates the stored lease
expiry so a newly opened SQLite store can reclaim the event without sleeping.
The receiver identifies the
identical event as a duplicate and acknowledges it. The test confirms two HTTP
attempts produce one accepted event and the local outbox is marked delivered
only after the restarted sender receives the retry acknowledgement.

Run it with:

```bash
.venv/bin/python -m pytest -q tests/integration/test_pii_audit_forwarder_receiver.py
```

This validates the sender's real local HTTP path and the receiver-side
idempotency contract under a lost acknowledgement. The fixture is not a
production SIEM: it does not prove durable receiver storage, TLS termination,
real credentials, SIEM schema acceptance, immutable retention, access control
or operational alerting. Complete those checks against the selected receiver
before production sign-off.

## Task 17.12 — Receiver failure classification and dead-letter recovery

**Status: permanent HTTP rejection handling, bounded transient retries, and operator redrive implemented and locally tested; production receiver behavior remains unverified.**

The HTTP sink classifies authentication, authorization, schema/contract
rejections and redirects as permanent failures. These events are moved directly
to the dead-letter state instead of repeatedly retrying an invalid request.
HTTP 408, 425 and 429 responses, 5xx responses, and transport errors remain
retryable under the configured bounded exponential-backoff policy. Receiver
response bodies are never persisted or logged because they may echo submitted
metadata or include sensitive diagnostics; only a sanitized exception type is
stored in the outbox.

After an operator has corrected the receiver configuration or contract issue,
dead-lettered events can be requeued without changing their event IDs or payloads.
This preserves the receiver's idempotency key even when the first attempt may
have been accepted before an acknowledgement was lost. The command verifies
the existing private database and schema before opening it for modification,
and requires an explicit `--confirm` flag:

```bash
# Requeue exactly one event after inspecting and resolving the cause.
.venv/bin/python -m backend.api.audit_db_maintenance redrive \
  --database "$SOURCE_DB" --event-id "$EVENT_ID" --confirm

# Requeue all dead-lettered events only after the receiver is healthy.
.venv/bin/python -m backend.api.audit_db_maintenance redrive \
  --database "$SOURCE_DB" --all-dead-lettered --confirm
```

Prefer the single-event form for controlled recovery. Redrive does not send an
event itself; it resets the selected outbox state so the normal forwarder can
retry it. Never redrive while authentication, receiver schema, or availability
problems remain unresolved. Unit and loopback integration tests cover permanent
401/409 rejection, transient status retry, explicit confirmation, preserving
payload identity, and refusal to create a database at a misspelled path.

## Task 17.13 — Controlled audit database restore

**Status: verified atomic restore command implemented and locally tested; target-host restore and recovery objectives remain unverified.**

`restore_audit_database()` restores only a verified private audit snapshot. It
uses the SQLite online backup API through a private temporary file, validates
the three required tables and SQLite integrity, then atomically installs the
result. It rejects a destination with `-wal`, `-shm` or `-journal` sidecars so
old SQLite journal state cannot be applied to the restored file. Replacing an
existing destination requires explicit `--replace`.

The CLI also requires an explicit `--confirm-offline` acknowledgement:

```bash
.venv/bin/python -m backend.api.audit_db_maintenance restore \
  --backup "$BACKUP_FILE" \
  --destination "$SOURCE_DB" \
  --replace --confirm-offline
```

Stop every API process and audit forwarder before running restore. The command
cannot independently detect processes holding the database open; the flag is
an operator assertion, not a lock. After restore, check aggregate audit metrics
and receiver delivery. An older snapshot can replay events, so receiver-side
idempotency retention must cover the backup/restore replay window. Local tests
cover confirmation, overwrite protection, source integrity, sidecar refusal,
atomic replacement and private file/directory permissions; no deployment host
or encrypted off-host backup service has been exercised.

## Task 17.14 — Audit backup integrity manifest

**Status: SHA-256 manifest creation and verification implemented and locally tested; independent manifest protection and signed provenance remain deployment responsibilities.**

`create_audit_backup_manifest()` writes an atomic, mode-`0600` JSON manifest
beside the backup by default or to an explicitly supplied private directory.
It records a format version, creation timestamp, backup basename, byte size,
SHA-256 digest and aggregate counts for the three required audit tables. It
contains no event payloads, request IDs, tenant IDs, owner IDs or PII categories.
The writer uses no-clobber installation unless `--replace` is explicitly passed.

Create and verify a manifest:

```bash
.venv/bin/python -m backend.api.audit_db_maintenance manifest \
  --database "$BACKUP_FILE" --manifest "$MANIFEST_FILE"
.venv/bin/python -m backend.api.audit_db_maintenance verify \
  --database "$BACKUP_FILE" --manifest "$MANIFEST_FILE"
```

A restore can verify the manifest before replacing its destination by passing
`--manifest "$MANIFEST_FILE"` together with `--confirm-offline` and, for an
existing destination, `--replace`. Verification checks the database integrity,
manifest schema, filename, byte size, SHA-256 and table counts before restore.
Tests confirm that database changes after manifest creation are detected and
that a mismatched manifest prevents replacement of the existing destination.

A plain SHA-256 manifest is not a digital signature. An attacker who can modify
both the backup and its manifest can recompute the digest. Keep manifests in a
separately controlled, preferably immutable/off-host location; use the signed
manifest extension below when the deployment controls a trusted Ed25519 key.

## Task 17.15 — Signed audit backup manifests

**Status: optional Ed25519 signing and trusted-key verification implemented and locally tested; key custody, rotation and remote immutable storage remain deployment responsibilities.**

Task 17.14's checksum-only manifests remain supported. To add authenticity,
`create_audit_backup_manifest()` can sign the canonical JSON representation of
the manifest metadata (version, timestamp, database basename, byte size, SHA-256,
table counts, signature algorithm and key ID) with an Ed25519 private key. The
signature does not include database event contents. The key ID and algorithm are
covered by the signature so they cannot be changed independently.

The private PEM key must be in a regular file under an owner-only (`0700`)
directory with mode `0600`; symlinks, group/world-readable files, non-Ed25519
keys, oversized files and malformed PEM data are rejected. The private key is
optional at manifest creation, but signing requires both the private key path
and a stable key ID. Verification of a signed manifest requires both the trusted
public key path and the expected key ID. A signed manifest cannot fall back to
checksum-only verification when the trusted key is missing. Unsigned manifests
continue to use the Task 17.14 checksum verification path.

Example key creation (keep the private key outside the backup and manifest
locations; `umask 077` applies to newly created files):

```bash
umask 077
KEY_ROOT=/mnt/restricted-audit-keys/knowledgepilot
install -d -m 0700 "$KEY_ROOT"
openssl genpkey -algorithm ED25519 \
  -out "$KEY_ROOT/audit-manifest-private.pem"
openssl pkey -in "$KEY_ROOT/audit-manifest-private.pem" -pubout \
  -out "$KEY_ROOT/audit-manifest-public.pem"
chmod 0600 "$KEY_ROOT/audit-manifest-private.pem" \
  "$KEY_ROOT/audit-manifest-public.pem"
```

Create and verify a signed manifest:

```bash
KEY_ID=audit-prod-2026
.venv/bin/python -m backend.api.audit_db_maintenance manifest \
  --database "$BACKUP_FILE" --manifest "$MANIFEST_FILE" \
  --signing-key "$KEY_ROOT/audit-manifest-private.pem" --key-id "$KEY_ID" \
  --replace
.venv/bin/python -m backend.api.audit_db_maintenance verify \
  --database "$BACKUP_FILE" --manifest "$MANIFEST_FILE" \
  --public-key "$KEY_ROOT/audit-manifest-public.pem" --key-id "$KEY_ID" \
  --require-signature
```

For restore, pass the same `--public-key` and `--key-id` options alongside
`--manifest`, `--require-signature` and `--confirm-offline`, or use the
trusted-key directory described in Task 17.16. Restore verifies the staged copy
before destination installation as described in Task 17.17. Trust public keys
through a separate authenticated configuration channel; do not fetch replacement
keys from the manifest itself.
Keep old public keys available for the maximum backup-retention/recovery window
when rotating signing keys. This implementation reads unencrypted PEM keys from
owner-only files; it does not integrate a KMS/HSM, rotation automation, encrypted
key storage, off-host backup, or immutable manifest retention. Use a KMS/HSM-backed
signing service where those controls are required. Local tests cover valid
signatures, altered metadata, wrong keys, key-ID mismatch, unsafe key-file
permissions and signed CLI restore.

## Task 17.16 — Trusted audit-manifest keyring and rotation

**Status: explicit trusted-key directory resolution and key revocation by allowlist removal implemented and locally tested.**

The verification and restore commands can now use either one explicit
`--public-key` file or an owner-only `--trusted-key-dir`. A keyring directory
contains one public PEM file per stable key ID, named
`<key-id>.pub.pem`. The directory must be a real, non-symlink directory with
mode `0700`; each public key file must be a regular, non-symlink file with mode
`0600`. Key IDs are validated before they are used as filenames. The two key
selection modes are mutually exclusive, and the operator must still supply the
expected `--key-id`; the manifest cannot choose its own trust anchor.

For rotation, add the new public key while retaining the prior public key for
all backups that may still need restoration. Sign new manifests with the new
private key and key ID. Verify or restore an older backup by selecting its
original key ID. To revoke a key for future verification, remove its public key
file from the trusted directory. A missing or revoked key fails closed; the
implementation never falls back to another key in the directory.

```bash
umask 077
TRUSTED_KEY_DIR=/mnt/restricted-audit-keys/knowledgepilot/trusted
install -d -m 0700 "$TRUSTED_KEY_DIR"
install -m 0600 "$KEY_ROOT/audit-manifest-public.pem" \\
  "$TRUSTED_KEY_DIR/audit-prod-2026.pub.pem"

.venv/bin/python -m backend.api.audit_db_maintenance verify \\
  --database "$BACKUP_FILE" --manifest "$MANIFEST_FILE" \\
  --trusted-key-dir "$TRUSTED_KEY_DIR" --key-id audit-prod-2026 \\
  --require-signature

# For a planned rotation, add the new public key before signing new backups.
install -m 0600 "$KEY_ROOT/audit-manifest-2027-public.pem" \\
  "$TRUSTED_KEY_DIR/audit-prod-2027.pub.pem"
```

Removing a key from this directory affects subsequent CLI invocations only. It
does not revoke signatures already accepted by a separate process, alter stored
manifests, or replace the need for a deployment incident/revocation procedure.
Keep trusted keys and the directory protected from the same administrative
boundary as the backup operator. Local tests exercise verification with old and
current keys, signed restore with the old key, directory-permission rejection,
key-ID traversal rejection, symlink rejection and missing-key fail-closed
behavior. This is a file-based allowlist, not an automated key-management
service or KMS/HSM integration.

## Task 17.17 — Verify the staged restore artifact before installation

**Status: restore now verifies the exact staged bytes against the supplied manifest and trusted key before atomic installation; local integrity and failure-preservation tests pass.**

Previously, the CLI verified the source backup path and then invoked a separate
copy operation. If that source path were replaced between verification and the
copy, the installed database could differ from the signed bytes. Restore now
opens the backup without following symlinks, copies it byte-for-byte into a
private `0700` staging directory on the destination filesystem, checks that the
source file identity and timestamps did not change while it was read, and
verifies SQLite integrity/schema plus the checksum manifest and optional
Ed25519 signature against the staged copy. The staged filename retains the
backup basename so it is checked against the manifest's database-name binding.

Only after staged verification succeeds does restore atomically install those
same bytes: a hard link provides no-clobber behavior by default, while
`--replace` uses atomic replacement. The destination directory is synced after
installation. Failed signature, hash, schema or copy checks leave an existing
destination untouched. The staged file is not rewritten through SQLite after
verification, so the installed file remains byte-identical to the signed backup.

The CLI performs the signature verification as part of the restore operation;
it does not rely on a separate preflight verification of the source path. This
protects against source-path replacement between the check and installation.
The operator must still stop every API and outbox process and pass
`--confirm-offline`; the flag is an operator assertion, not process discovery.
Tests cover signed restore, byte-for-byte identity, mismatch rejection before
replacement, no-clobber behavior, invalid-source rejection and destination
preservation.

## Task 17.18 — Explicit signature-required verification and restore policy

**Status: optional fail-closed signature policy implemented for manifest verification and restore; checksum-only workflows remain available when the policy is not requested.**

The CLI now exposes `--require-signature` on both `verify` and `restore`. This
option requires all three controls: a manifest, an operator-selected trusted
public key (direct `--public-key` or `--trusted-key-dir`), and the expected
`--key-id`. Verification rejects an unsigned manifest even when its SHA-256
digest and database schema are valid. A missing trust anchor is an error; the
command does not downgrade to checksum-only verification.

Without `--require-signature`, the existing checksum-only workflow remains
available for deployments that deliberately store manifests under a separate
trusted or immutable control boundary. Signed manifests still require a matching
trusted public key and expected key ID even when the flag is omitted. The new
option makes the operator's signed-only policy explicit and guards against
accidentally accepting a replacement unsigned manifest during recovery.

For production restore of signed backups, include `--require-signature` with
the selected trusted key and expected key ID. Tests cover missing manifest or
trust configuration, unsigned-manifest rejection for both verification and
restore, preserving an existing destination after rejection, and successful
signed restore with the explicit policy.

## Task 17.19 — Repository-level security threat-model baseline

**Status: engineering draft created; independent security review and deployment-owner sign-off remain outstanding.**

`docs/security-threat-model.md` records the current system purpose, assets,
actors, trust boundaries, repository-evidenced controls, STRIDE abuse cases,
residual risks, and production release gates. It explicitly separates controls
implemented in code from controls that require a real identity provider,
remote Qdrant, gateway, SIEM receiver, monitoring host, protected backup
infrastructure, or target-host testing. The document is a review baseline, not
a penetration-test report or security certification. Named reviewers must
challenge the assumptions, assign owners to open risks, and record risk
acceptance before production approval.

## Task 17.20 — Targeted multilingual and cross-script prompt-injection checks

**Status: implemented and locally regression-tested for selected high-confidence phrases; this is not comprehensive multilingual or adaptive-attack coverage.**

The deterministic scanner now recognizes explicit instruction-override phrases in
Spanish, French, German, and Portuguese in addition to its existing English
patterns. Scan normalization also maps a small, auditable set of Cyrillic and
Greek homoglyphs to their Latin lookalikes after compatibility normalization
and removal of zero-width/bidirectional controls. Finding codes are deduplicated
when multiple patterns identify the same category in one input.

Regression cases cover all four language patterns, Cyrillic and Greek
homoglyph substitution, benign Spanish security-related text, and duplicate
finding behavior. These are deterministic unit fixtures, not a representative
language benchmark. They do not cover arbitrary translations, mixed-language
paraphrases, transliteration, all Unicode confusables, leetspeak, semantic or
adaptive attacks. NeMo/Presidio configuration, governed representative
multilingual evaluation, and deployment-host testing remain separate gates.

## Task 17.21 — Cross-surface multilingual prompt-injection regression tests

**Status: implemented and locally regression-tested.**

Added explicit tests that route the selected multilingual override fixtures
through the conversation-history and retrieved-context scanner methods. The
retrieved-context assertion checks that the report identifies only the affected
evidence ID and does not expose the source passage. Together with Task 17.20's
user-input fixtures, these tests verify the shared deterministic patterns are
active across the three untrusted-input surfaces. They remain unit-level
coverage and do not measure production attack-detection effectiveness.

## Task 17.22 — Escape untrusted model text in Markdown answer rendering

**Status: implemented and locally regression-tested.**

`render_markdown_answer()` now treats generated claim text and abstention
reasons as untrusted text. It collapses whitespace to prevent injected block
structure, escapes Markdown inline metacharacters that could create links,
images, emphasis or code spans, and HTML-escapes angle brackets and ampersands.
The renderer's own bullets, headings, numbered citation markers and source code
spans remain application-controlled. Source labels continue to use the existing
backtick-safe inline-code renderer.

Regression tests cover raw HTML/script-like text, a `javascript:` Markdown
link, emphasis injection, newline-to-heading injection, and abstention reasons.
This protects the text emitted by this renderer; clients must still use a
maintained Markdown renderer with raw HTML disabled and must not decode escaped
entities before rendering.

## Task 17.23 — Deployment identity and Qdrant security test harness

**Status: opt-in deployment test harness implemented; no live deployment result is claimed.**

Added two deployment-only integration suites. The OIDC suite uses the configured
real JWKS endpoint to verify a short-lived token for the configured issuer and
audience, confirms `documents:read` produces a tenant/owner scope, confirms a
valid token without that scope is denied, and rejects a token signed by the same
issuer but minted for a different audience. Supply these environment variables
through the deployment's protected secret/configuration mechanism:

- `AUTH_JWKS_URL`, `AUTH_ISSUER`, and `AUTH_AUDIENCE`.
- `AUTH_TEST_ACCEPTED_TOKEN`: short-lived token with `documents:read`.
- `AUTH_TEST_NO_READ_SCOPE_TOKEN`: valid token for the same issuer/audience
  without `documents:read`.
- `AUTH_TEST_WRONG_AUDIENCE_TOKEN`: token signed by the configured issuer and
  discoverable through the configured JWKS, but with a different audience.

The Qdrant suite now requires `QDRANT_TEST_API_KEY`, verifies that both an
anonymous client and a client with a deliberately invalid key receive HTTP 401
or 403, then connects with the configured key. It creates a uniquely named
temporary collection and checks a two-tenant/two-owner fixture, including owner
isolation, tenant-wide reads, cross-tenant isolation, and exclusion of legacy
unscoped points. The test deletes only its own temporary collection.

Run both suites from the repository root after injecting real deployment values:

```bash
.venv/bin/python -m pytest -q -rs \
  tests/integration/test_live_oidc_authorization.py \
  tests/integration/test_live_qdrant_tenant_scope.py
```

Tokens and API keys are secrets: inject short-lived test credentials from a
secret manager or protected CI environment; do not paste them into source,
commit them, or include them in logs. The current workspace has no configured
OIDC test tokens or Qdrant test endpoint/key, so these live suites remain
skipped locally. This task adds reproducible verification but does not establish
that any production identity provider or Qdrant server is correctly configured.

## Task 17.24 — Tenant/owner isolation for retrieval and destructive vector operations

**Status: repository-level audit completed; unscoped Qdrant document deletion closed and regression-tested.**

The API search endpoint and both conversation-turn modes construct retrieval
requests from `TenantOwnerDocumentPolicy.authorize()` results, not public
request fields. Dense retrieval applies tenant and optional owner filters in the
Qdrant query itself. BM25 applies the same filters while selecting postings;
hybrid retrieval passes the unchanged scoped request to both branches; reranking
only reorders the already-scoped candidate set; and query refinement copies the
original request when issuing alternative searches. The query-embedding cache
stores vectors, not retrieval results, so each request still executes its own
authorization-filtered search.

The audit found that the lower-level
`QdrantVectorStore.delete_by_document_id()` method previously filtered only by
document ID. A colliding ID could therefore have removed points belonging to a
different tenant or owner if this internal method were used in a multi-tenant
deletion workflow. It now requires nonblank `tenant_id` and `owner_id` keyword
arguments and combines all three values in the Qdrant delete filter. Those
scope values must be passed from the authenticated service layer, never copied
from client input or document metadata. Regression coverage uses the same
document ID in another tenant and for another owner, and verifies both remain
after the scoped delete.

There is currently no public document-delete API route; this hardening protects
the data-layer primitive before such a route is introduced. Any future route
must authorize the principal first and pass the resulting tenant/owner scope.
The code audit and local tests do not replace the live remote-Qdrant test from
Task 17.23 or a deployment-wide review of every service integration.

## Task 17.25 — Composed retrieval tenant/owner isolation regressions

Added `tests/integration/test_retrieval_tenant_owner_isolation.py` using a real
in-memory Qdrant collection and the production dense, BM25, hybrid, query
refinement, and reranking components. The fixture deliberately indexes the
same document ID under two tenants and two owners, plus a legacy point without
scope metadata. Six retrieval configurations (including refinement layered on
reranking layered on hybrid retrieval) are checked for owner-scoped and
tenant-wide results. A second set of cases verifies every configuration
returns no hits for an explicit empty document allow-list and does not invoke
the encoder, query refiner, or reranker. The 24-case suite passes locally; it
complements, but does not replace, the remote Qdrant integration checks from
Task 17.23.

## Security evaluation and operational gates

The 12-case Security Golden suite is AI-reviewed and can be used as a small
regression diagnostic. Its review was not blind and the labels are not
independent ground truth; do not use its metrics as a production security
effectiveness claim. Pending or incomplete cases remain blocked by the loader.
The PII benchmark above is a synthetic regression measurement only. Broader
evaluation with appropriately governed, representative and independently
labelled data is still needed to estimate production precision, recall,
false-positive rates, language coverage and redaction quality.

Before treating Module 4 as production-approved, complete the following
external gates: review the threat model and per-surface PII actions; evaluate
PII detection on appropriately governed representative data; measure sidecar
startup, throughput, p95/p99 request latency and worker restart behavior on the
target host; test concurrent requests and multi-replica operation; forward
local PII audit events to the chosen centralized audit/monitoring system;
review PII retention and backup controls; and validate downstream
rendering/tool sinks. Malware scanning, embedding-poisoning detection and
adaptive/multilingual prompt-injection coverage remain separate hardening work.

## Validation and known gaps

- Native scanner + generation-service regression tests remain in the full suite.
- Golden Dataset schema/loader tests retain their approval gate.
- NeMo IORails smoke and isolated worker regression tests run in `.venv`/`.venv-guardrails`.
- PII/DLP worker and policy tests run in `.venv`/`.venv-pii`, including fail-closed scanner errors and all four actions.
- End-to-end unit tests cover sync/stream generation and ingestion integration.
- NeMo and its dependencies remain isolated from production and Ragas environments.
- Existing generation evidence, citation and semantic-verification checks remain enabled.

Not yet complete: independent evaluation of AI-reviewed Golden labels,
representative PII precision/recall evaluation, malware scanning for uploaded
documents, semantic/adaptive and multilingual prompt-injection detection,
security load/latency testing on the deployment host, centralized alert delivery,
and a formal threat-model review. Do not treat this module as a production
security certification.
