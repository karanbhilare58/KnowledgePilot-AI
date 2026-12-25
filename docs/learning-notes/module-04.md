# Module 4 — AI Security and Guardrails

**Status: implementation foundation in progress; independent security review and production NeMo deployment remain outstanding.**

This module adds layered protection around KnowledgePilot's ingestion, retrieval,
conversation and answer-generation boundaries. The deterministic scanner is
integrated into the answer service. NVIDIA NeMo Guardrails is installed and
tested in a separate environment using its check-only IORails API; it is not
yet a production API dependency or a second generation service.

## Threat model and existing controls

### OWASP GenAI risk mapping

The current implementation maps to parts of the OWASP GenAI Security Project's
2026 risk taxonomy:

| OWASP risk | KnowledgePilot coverage | Remaining gap |
|---|---|---|
| [LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) | Current user question, conversation history and retrieved passages are scanned; untrusted context is delimited and treated as data | Regex checks do not cover semantic, cross-lingual or adaptive attacks; expand approved red-team cases |
| [LLM02:2026 Sensitive Information Disclosure](https://genai.owasp.org/llm2026/llm022026-sensitive-information-disclosure/) | Output patterns detect several API-key, bearer-token and private-key formats; retrieval ACLs are enforced before generation | No general PII/NER or classifier-based DLP yet; metadata, logs and embedding export controls need separate review |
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
| Current user question | Direct prompt injection, role override or secret extraction | New input scanner before retrieval and provider generation |
| Conversation history | Malicious instruction persisted in an earlier turn | New history scanner; history remains untrusted in the system prompt |
| Retrieved passages | Indirect prompt injection or poisoned source text | New scan of the exact bounded evidence context before prompt construction |
| Generated answer | API key, bearer token or private-key disclosure | New output secret-pattern check before claims are returned |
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
current NeMo configuration is a tested input/output guardrail prototype, not
an attached production NeMo service. Before production deployment, measure
latency, review the optional rails/dependencies, decide whether NeMo runs
in-process or as a separately managed service, and validate failure behavior.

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
treated as production-complete. PII classification, malware scanning,
embedding-poisoning detection and signed source provenance remain separate
hardening items.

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

## Validation and known gaps

- Native scanner + generation-service regression tests: 44 passed.
- Golden Dataset schema/loader tests: 15 passed.
- NeMo IORails check-only regression: 1 passed, one upstream deprecation warning.
- NeMo and its dependencies remain isolated from production and Ragas environments.
- Existing generation evidence, citation and semantic-verification checks remain enabled.

Not yet complete: independent approval of both Golden Dataset templates, full
PII/DLP coverage, malware scanning for uploaded documents, semantic/adaptive
prompt-injection detection, a NeMo production service integration, security
load/latency testing, and a formal threat-model review. Do not treat this
module as a production security certification.