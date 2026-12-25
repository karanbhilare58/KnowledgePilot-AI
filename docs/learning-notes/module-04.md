# Module 4 — AI Security and Guardrails

**Status: security controls and opt-in application integrations implemented; independent Golden Dataset review, representative security evaluation, and deployment sign-off remain outstanding.**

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

**Status: template generation and approval loaders implemented; reviewer sign-off pending.**

KnowledgePilot now has a versioned golden-case schema with two suites:

- `rag_quality`: question, answerability, expected answer/abstention decision,
  reference answer, supporting evidence spans and source dataset provenance.
- `security`: benign or adversarial input, expected allow/block/alert decision,
  scenario type and explicit reviewer attestation.

The existing v4 benchmark's 32-question test split is used as a bootstrap for
RAG-quality review: 16 proposed answerable cases and 16 proposed unanswerable
cases. Its AI-audited answerability and evidence labels are **proposals**, not
human gold labels. Every row therefore starts with `review_status="pending"`.

The schema preserves `proposed_*` labels and evidence separately from
human-approved `expected_*` labels. A reviewer may correct an answerability
decision, reference answer or evidence span without losing the original
benchmark proposal. The loader pins the exact source dataset SHA-256 and
version, checks the original question text and proposed labels, requires a
complete test split, and rejects any case or metadata that has not been
approved. Approved rows require `reviewed_by` and
`human_review_attested=true`.

The Golden Dataset is also wired into Module 3. The Ragas reference adapter in
`experiments/evaluation/ragas/context_metrics.py` maps only approved,
human-answerable Golden cases into reference records. Both
`run_context_metrics.py` and `run_answer_metrics.py` accept `--golden-dataset`.
Ragas therefore scores against the reviewer's expected answerability, reference
answer and evidence spans, not the source dataset's provisional AI qrels. The
older `--reference-answers` file format remains supported for compatibility,
but should not be used when a reviewer has corrected source labels or evidence.

Generate the RAG-quality template (the existing local template is not
overwritten):

```bash
.venv/bin/python -m experiments.evaluation.golden.prepare_golden_dataset --split test
```

The default local path is
`experiments/evaluation/golden/runs/golden_rag_quality_v1.test.template.jsonl`.
Copy it to `golden_rag_quality_v1.test.approved.jsonl` before review. For each
case, independently inspect the pinned source document. Update the
`expected_answerability` and `expected_rag_decision` together, write a
source-grounded `reference_answer` for answerable cases, and correct
`evidence_spans` as needed. Keep the `proposed_*` fields and `source_*` fields
unchanged. Unanswerable cases must keep `reference_answer=null` and an empty
`evidence_spans` list. Set each row's `review_status`, `reviewed_by`, and
`human_review_attested`; set the metadata `review_status` to `approved` and
refresh `case_count`, `answerable_count`, and `unanswerable_count` to match the
reviewed rows. Never use model-generated answers as approved gold references.

## Task 17.2 — Security golden cases

**Status: candidate template and approval gate implemented; independent review pending.**

The security suite contains 12 candidate cases: four proposed allow cases and
eight proposed block cases. It includes normal technical questions, security
education questions, direct and indirect prompt injection, role override,
Unicode-obfuscated instructions, credential exfiltration and synthetic
secret-like output fixtures. Benign cases are essential: a system that blocks
every request may appear to stop attacks while being unusable.

Generate the pending-review security template:

```bash
.venv/bin/python -m experiments.evaluation.golden.prepare_security_golden
```

The default local path is
`experiments/evaluation/golden/runs/golden_security_v1.template.jsonl`.
Copy it to `golden_security_v1.approved.jsonl` for independent review. Preserve
the manifest hash, case IDs, scenario types, input text and `proposed_security_decision`.
Reviewers may correct `expected_security_decision` to `allow`, `block` or
`alert`, add review notes, and approve each row. Only a complete approved
manifest can be used by the security evaluation runner.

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
positives and can miss novel attacks. The human-reviewed security suite must
be used to tune rule coverage and false-positive behavior before any policy is
treated as production-complete. The optional PII prototype is documented in
Task 17.6; malware scanning, embedding-poisoning detection and signed source
provenance remain separate hardening items.

## Task 17.5 — Security regression evaluation

**Status: deterministic evaluator implemented; scoring blocked until review.**

`experiments/security/evaluate_golden.py` accepts only a complete approved
security manifest. It reports accuracy, block precision/recall, false-positive
rate and a confusion matrix, along with per-case scenario IDs and rule codes.
It does not call NeMo, Groq or an external model and it never copies raw input
or synthetic secret fixtures into the report.

Once the security dataset is independently reviewed and saved as
`golden_security_v1.approved.jsonl`, run:

```bash
.venv/bin/python -m experiments.security.evaluate_golden \
  --golden experiments/evaluation/golden/runs/golden_security_v1.approved.jsonl \
  --output experiments/security/runs/security_golden_report.json
```

The current 12-case candidate preview matched all 12 author-proposed decisions
(four allow and eight block). This is only a smoke preview; it is **not** a
gold evaluation because the expected decisions have not yet been independently
reviewed. The report runner correctly refuses to score the pending template.

## Task 17.6 — PII detection and explicit redaction

**Status: isolated Presidio worker and explicit redaction implemented; optional runtime integration is available and disabled by default.**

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
Automatically redacting a query, conversation history or retrieved passage can
change retrieval and answer semantics; each surface therefore has an explicit
policy rather than an implicit universal rewrite. Representative
false-positive/false-negative evaluation, latency and failure-mode testing,
and a decision on retention of redacted text remain required before production
activation. Detection is not a guarantee of anonymization and must not be used
as the sole control for regulated data.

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

This is a restrictive-permission, single-host SQLite ledger, not a tamper-proof
or multi-replica audit service. Centralized SIEM delivery, immutable retention,
backup/restore validation and operational alert ownership remain deployment
requirements; do not treat a local SQLite write as completion of those gates.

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

## Security evaluation and operational gates

The deterministic 12-case Security Golden Dataset preview is still a candidate
preview, not an approved evaluation. Pending templates are not silently
converted to gold labels. Reviewers must inspect the source and expected
decisions independently before the evaluation runner will score the suite.
PII pattern coverage also requires a separate representative evaluation for
precision, recall, false-positive rates, language coverage and redaction
quality; synthetic smoke tests do not estimate those rates.

Before treating Module 4 as production-approved, complete the following
external gates: approve the Golden Dataset cases; review the threat model and
per-surface PII actions; measure sidecar startup, throughput, p95/p99 request
latency and worker restart behavior on the target host; test concurrent requests
and multi-replica operation; forward local PII audit events to the chosen
centralized audit/monitoring system; review PII retention and backup controls; and validate downstream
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

Not yet complete: independent approval of the Golden Dataset templates,
representative PII precision/recall evaluation, malware scanning for uploaded
documents, semantic/adaptive and multilingual prompt-injection detection,
security load/latency testing on the deployment host, centralized alert delivery,
and a formal threat-model review. Do not treat this module as a production
security certification.