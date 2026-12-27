# KnowledgePilot AI security threat model

**Status: engineering draft for owner and deployment-team review. This document is not an independent security assessment, a penetration-test report, or production sign-off.**

**Scope reviewed:** repository state through Task 17.18 on `main`.

**Review boundary:** this draft describes controls visible in the repository and its tests. It does not claim that deployment-owned settings, identity-provider behavior, infrastructure, monitoring, or operational procedures have been verified.

## 1. System purpose and security objectives

KnowledgePilot AI ingests tenant-owned technical documents, indexes their content, retrieves evidence for user questions, and produces source-grounded answers with citations. It also stores conversation history and privacy-safe security audit metadata.

The principal security objectives are:

1. **Tenant confidentiality:** a principal can retrieve only documents authorized by its verified tenant and owner scope.
2. **Conversation confidentiality and integrity:** conversation reads, writes, replay, and deletion are restricted to the owning tenant and subject; clients cannot forge system or assistant history.
3. **Evidence integrity:** generated factual claims must be tied to the exact retrieved evidence context; unsupported or invalid answers must fail closed.
4. **Processing isolation:** uploaded files and retrieved passages are untrusted; parser execution, model prompts, and downstream output handling must not grant them authority.
5. **PII minimization:** matched values and source text must not enter security audit records or operational logs; configured PII policy must be applied at the intended processing surfaces.
6. **Audit recoverability:** security events and backups must be protected, verifiable, recoverable, and forwarded to an independently controlled destination where required.
7. **Availability within explicit budgets:** requests, parsing, retrieval, model calls, sidecars, and background delivery must have bounded resource use and fail safely.

## 2. System and deployment assumptions

The reviewed implementation is a modular-monolith FastAPI service. The default runtime uses a Qdrant vector store, Sentence Transformers embeddings, Groq chat completions, SQLite conversation storage, and a SQLite upload/PII audit ledger. Optional Presidio-based PII/DLP and NeMo Guardrails workers are separately configured. Document parsing is delegated to a Bubblewrap worker.

The documented deployment example is a single-host Nginx reverse proxy in front of loopback-only Uvicorn. It is a template, not a deployed configuration. The local SQLite stores are single-host components; they are not distributed transactional stores. The PII audit forwarder uses at-least-once HTTP delivery and requires receiver-side idempotency.

The following deployment facts are **not established by repository tests** and must be confirmed by the deployment owner:

- Actual OIDC issuer, audience, JWKS endpoint, key rotation behavior, claim mapping, and scope issuance.
- Remote Qdrant endpoint, server-side API-key enforcement, network ACLs, tenant/owner re-indexing, backup, and restore controls.
- TLS termination, Nginx syntax and runtime behavior, firewall rules, distributed rate limiting, and real client IP trust configuration.
- Whether Bubblewrap and unprivileged user namespaces are available and correctly configured on the target host; malware scanning and host-kernel hardening.
- Whether NeMo and Presidio are enabled, their effective per-surface actions, sidecar deployment behavior, and representative detection quality.
- The real SIEM receiver contract, authentication, durable idempotency, immutable retention, alert routing, and monitoring credential lifecycle.
- Encryption and access controls for SQLite volumes, off-host backups, signing keys, and target-host restore procedures.

No production traffic, customer dataset, real secret, or deployment credential was inspected for this draft.

## 3. Assets and security impact

| Asset | Security properties to protect | Impact if compromised |
|---|---|---|
| Uploaded source documents and extracted text | Confidentiality, integrity, tenant ownership | Cross-tenant disclosure, poisoned evidence, malicious parser input |
| Embeddings, chunk metadata, and Qdrant payloads | Tenant/owner scope, document provenance, integrity | Unauthorized retrieval, stale or poisoned search results |
| JWTs and verified principal claims | Authenticity, issuer/audience binding, expiry, scope integrity | Account impersonation or privilege escalation |
| Groq, Qdrant, SIEM, and sidecar credentials | Confidentiality, least privilege, rotation | Unauthorized service access, data disclosure, audit suppression |
| Conversation messages and idempotency records | Tenant/owner isolation, confidentiality, integrity, retention | Private conversation disclosure or replay/corruption |
| PII findings and security audit events | Data minimization, integrity, retention, availability | Sensitive metadata disclosure, loss of incident evidence |
| Backup databases, manifests, and signing keys | Confidentiality, integrity, authenticity, recoverability | Audit-history exposure, rollback, undetected backup substitution |
| Golden datasets and evaluation artifacts | Provenance, label integrity, access control | Misleading quality claims or unsafe policy calibration |
| Runtime configuration and deployment host | Confidentiality, integrity, availability | Service compromise, security-control bypass, persistent access |

## 4. Actors and trust boundaries

### Actors

- **Unauthenticated internet client:** may probe endpoints, submit malformed requests, or attempt resource exhaustion.
- **Authenticated tenant user:** may submit questions and upload documents within granted scopes; must not gain access to another owner or tenant.
- **Malicious document author:** can construct adversarial PDF, DOCX, TXT, or HTML input and indirect prompt-injection content.
- **Compromised or misconfigured identity provider:** can issue invalid, over-scoped, or incorrectly tenant-bound tokens, or disrupt JWKS availability.
- **Compromised model or external service:** may return malicious, inaccurate, malformed, or unavailable responses; provider-held content is outside the application's direct control.
- **Privileged host or database operator:** can access or alter local files and processes unless controls outside the application enforce separation of duties.
- **SIEM/monitoring receiver operator:** controls the remote acceptance, deduplication, retention, and access policy for forwarded security events.

### Boundaries

| Boundary | Data crossing it | Main concern |
|---|---|---|
| B1 — Client to gateway/API | Bearer token, question, upload bytes, conversation identifiers | Authentication, TLS, request limits, untrusted input |
| B2 — API to identity provider | JWKS retrieval and token-verification dependencies | Trust in issuer/key material, availability, key rotation |
| B3 — API to Qdrant/vector index | Query vectors, chunk IDs, tenant/owner filters, document content | Authorization filter completeness, service credentials, index integrity |
| B4 — Upload service to parser worker | Untrusted file and parser output | Parser exploitation, archive/resource abuse, sandbox escape |
| B5 — Retrieval/history to LLM and guardrails | User prompt, conversation history, retrieved passages | Indirect prompt injection, PII disclosure, provider retention, unsafe tool/output handling |
| B6 — API to local SQLite stores | Conversation text, identifiers, audit metadata | File permissions, host access, retention, corruption, backup exposure |
| B7 — PII outbox to SIEM receiver | Privacy-safe event metadata, bearer credential, idempotency key | Transport security, replay, receiver durability, retention, secret handling |
| B8 — Backup operator to backup/key storage | SQLite snapshot, manifest, signing and verification keys | Backup confidentiality, authenticity, rollback, key custody, restore correctness |

## 5. Existing controls and evidence

The following are implementation-level controls. Their presence does not imply that deployment configuration or production effectiveness has been independently verified.

| Area | Control evidenced in repository | Limitation / evidence still required |
|---|---|---|
| Authentication | Asymmetric JWT algorithm allow-list; required issuer, audience, subject, tenant, issued-at and expiry claims; JWKS-set TTL, bounded timeout and unknown-key refresh cooldown | Real OIDC configuration and issuer claim semantics are unverified |
| Authorization | Server-derived tenant and owner scope; elevated `documents:read:any` still retains tenant scope; conversation methods predicate by tenant and owner | Re-index legacy records with trusted metadata and verify the live remote service configuration |
| Retrieval | Tenant/owner filters are applied in retrieval code; opt-in live Qdrant integration test covers cross-tenant and unscoped legacy record exclusion | Test does not establish remote Qdrant API-key enforcement or production ACLs |
| Conversation API | Ownership-scoped operations, bounded history, quotas, idempotent turn reservations, and validated assistant persistence | SQLite is single-host; protect database, WAL, backups, and deployment filesystem |
| Generation | Bounded evidence context, strict structured-output parsing, citation-reference validation, question sufficiency check, claim-evidence verification, and fail-closed behavior | Model verifiers are fallible; evidence gate remains uncalibrated and fail-closed; clean independently judged end-to-end evaluation is outstanding |
| Prompt injection | Deterministic scanning of user input, history, retrieved context, and output; optional NeMo IORails integration | Scanner coverage is incomplete; NeMo is opt-in; adaptive and multilingual attacks need evaluation |
| PII/DLP | Optional per-surface allow/redact/block/alert policy; scanner failures fail closed; alert writes are metadata-only and fail closed on audit-write errors | Optional workers are disabled by default; representative precision/recall and policy review are outstanding |
| Upload parsing | File/type/size/page/chunk/extracted-text limits; Bubblewrap worker with reduced UID/capabilities, isolated namespaces, no network, bounded resources, and fail-closed startup | Bubblewrap shares the host kernel; no custom seccomp filter is described; malware scanning and target-host validation remain open |
| Application perimeter | Request schemas, bounded raw upload body, per-principal in-process limits, security response headers, and Nginx template | App limits are process-local; Nginx template is not deployed or target-host syntax-tested |
| Audit delivery | Local transactional outbox; HTTPS remote sink; bearer authentication; immutable event ID as `Idempotency-Key`; bounded retries and dead-letter handling; loopback HTTP receiver contract test | Local delivery semantics are tested, but the actual SIEM, receiver durability, immutable retention, and alert routing are not verified |
| Audit backups | SQLite online backup; private staging; integrity/schema checks; SHA-256 manifests; optional Ed25519 signature; trusted keyring; staged-byte restore verification; explicit offline and signature-required switches | File-based unencrypted PEM keys; no KMS/HSM, encrypted off-host destination, immutable retention, or target-host restore drill |
| Evaluation provenance | AI-only Golden records preserve model/prompt/source hashes and exact evidence validation | AI-reviewed records are not independent human ground truth and must not calibrate production security thresholds |

## 6. STRIDE threat analysis

Severity is a **preliminary qualitative engineering estimate**, not a measured risk score. Likelihood depends on deployment exposure, identity configuration, tenant data sensitivity, and operational controls that have not yet been reviewed.

| ID | STRIDE / threat scenario | Existing mitigation | Residual risk and next action | Preliminary severity |
|---|---|---|---|---|
| T-01 | **Spoofing:** forged, expired, wrong-issuer, wrong-audience, or algorithm-confused JWT is accepted | Asymmetric allow-list; signature, issuer, audience, expiry, issued-at, subject, tenant and `kid` checks | Configure a real IdP; verify claims/scopes and key rotation with deployment-issued tokens; test revocation and outage behavior | High until IdP validation |
| T-02 | **Elevation:** a user supplies or alters tenant/owner identifiers to read another tenant's documents | Principal-derived scope; client models omit identity fields; tenant filter remains mandatory for elevated owner-read scope | Verify every production retrieval path and existing indexed payload; conduct two-tenant/two-owner negative tests against deployed Qdrant | High |
| T-03 | **Information disclosure:** conversation ID guessing or cross-tenant API access reveals conversation history | Conversation IDs are not credentials; read/write/delete/idempotency storage operations include tenant and owner predicates | Validate API route coverage and filesystem/backup access; test deployed authorization policy with multiple principals | High |
| T-04 | **Tampering:** untrusted uploaded document alters parser behavior, corrupts extracted evidence, or exploits a parser | Type/signature checks, DOCX archive validation, bounded parsing, Bubblewrap isolation, read-only input and fail-closed worker | Keep parser dependencies patched; target-host sandbox validation; add malware/content scanning according to threat model; assess seccomp/kernel hardening | High |
| T-05 | **Tampering / Elevation:** indirect prompt injection in a document or conversation manipulates answer behavior or downstream sinks | Retrieved passages treated as untrusted data; deterministic scanner; optional NeMo; citation and semantic checks; generated claim and abstention text is escaped as inert single-line Markdown; no unrestricted tool execution in the current architecture | Targeted rules now cover selected Spanish, French, German, and Portuguese override phrases plus a small set of Cyrillic/Greek homoglyphs; test adaptive, paraphrased, transliterated, and cross-document injection, validate output rendering and future tool sinks, and retain bounded agent behavior | High |
| T-06 | **Information disclosure:** sensitive document or conversation content is sent to an external model provider or exposed in generated output | Bounded context; optional PII policy before model access and after generation; no source text in audit payloads | Confirm provider contractual/data-retention settings; choose and enable PII actions per surface; evaluate false negatives and redaction quality on governed representative data | High, deployment-dependent |
| T-07 | **Tampering:** malicious or stale Qdrant records bypass tenant ownership or poison evidence ranking | Server-side request filters in retrieval branches; live filter integration test; remote Qdrant requires HTTPS and API key in runtime configuration | Enforce server-side Qdrant authentication and network ACLs; re-index trusted metadata; add index provenance, poisoning monitoring, and restore validation | High |
| T-08 | **Denial of service:** upload, parser, model, JWKS, or retrieval work exhausts CPU, memory, threads, connections, or provider quota | Request/body limits, parser resource limits, JWKS timeout/cooldown, bounded context, and local rate limits | Deploy distributed edge limits; load-test target host; set provider quotas/circuit breakers and monitor sidecar saturation | Medium–High |
| T-09 | **Repudiation:** an operator or attacker alters/removes local audit history or denies an event was delivered | Restrictive SQLite permissions; transactional outbox; aggregate delivery metrics; signed backup manifests and staged restore verification | Local SQLite is not tamper-resistant against host administrators; send to independently controlled append-only SIEM and verify immutable retention | High |
| T-10 | **Information disclosure:** database, WAL, backup, manifest, or signing-key files are exposed through host permissions or backup storage | Private local directories/files; owner-only key files; bounded manifests; explicit deployment guidance | Verify actual volume permissions, encryption, off-host access policy, key custody, retention, and restore drill | High |
| T-11 | **Tampering / Repudiation:** checksum-only manifest is replaced together with a modified backup, or an older valid backup is replayed | Optional Ed25519 signature; operator-selected trusted key ID; `--require-signature`; staged copy verified before atomic installation | Require signature mode operationally; protect keyring and backup history from the same compromise; define rollback/freshness policy and independent retention controls | High |
| T-12 | **Denial of service / Repudiation:** SIEM outage, permanent receiver rejection, duplicate delivery, or forged receiver response causes event loss or false delivery state | Local transactional outbox; HTTPS; bearer token; event idempotency key; only 2xx marks delivered; bounded retries/dead letters; receiver contract test | Actual receiver contract and durable deduplication are unverified; configure alerts, test real failure codes and replay, and prove receiver retention | High |
| T-13 | **Elevation / Information disclosure:** leaked service credentials permit access to Qdrant, model provider, SIEM, or sidecars | Credentials are environment-configured; remote Qdrant and SIEM require secure transport; parser worker receives a cleared environment | Use secret manager, least-privilege service credentials, rotation and access logs; inspect deployment process/environment exposure | High |
| T-14 | **Denial of service:** SQLite single-host stores are used as if they were shared multi-replica transactional storage | Deployment notes explicitly prohibit assuming shared SQLite/NFS is a distributed database | Keep single-replica topology or migrate ledger, outbox and conversation state to supported shared transactional storage before scaling horizontally | High for multi-replica deployments |
| T-15 | **Information disclosure / Tampering:** logs, metrics, or traces expose user prompts, PII values, tenant labels, event payloads, or credentials | Metadata-only PII events; low-cardinality aggregate metrics; code avoids receiver response bodies and exception text in forwarder logs | Review all production log/trace exporters, Nginx access logs, APM capture, and SIEM payload retention; confirm no body/header capture | Medium–High |

## 7. Priority abuse cases and expected outcomes

### A. Cross-tenant document retrieval

**Attempt:** a valid tenant-A principal changes request parameters, guesses a document ID, supplies tenant-B metadata, or exploits an index record without trusted tenant metadata.

**Expected outcome:** tenant and owner filters are derived from the verified principal and applied inside every retrieval branch. Client-supplied scope is rejected or ignored; no result outside the authorized scope is returned. A production acceptance test must use at least two tenants and two owners against the deployed identity provider and Qdrant service, including legacy records with missing metadata.

### B. Indirect prompt injection through retrieved content

**Attempt:** an uploaded document contains instructions to reveal secrets, ignore policy, or manipulate a future model/tool call.

**Expected outcome:** document text remains untrusted evidence, not instructions or authority. Prompt/security scanners run on relevant surfaces, PII policy is enforced when enabled, claims remain tied to supplied evidence, and no tool action is authorized by retrieved text. Scanner and model-verifier failures must not silently bypass their configured fail-closed policy. Future tools require a separate capability and authorization design.

### C. Malicious document parser input

**Attempt:** a crafted file exploits a parser, expands into excessive work, or attempts filesystem/network access.

**Expected outcome:** invalid signatures/archives and configured size/page/chunk/text limits are rejected; parsing runs in the restricted worker and fails closed if Bubblewrap is unavailable. Target-host tests must confirm actual namespace, mount, UID, capability, timeout, and resource-limit behavior. Add malware scanning where required by the deployment threat model.

### D. Audit receiver outage or replay

**Attempt:** the receiver loses an acknowledgement, returns transient/permanent failures, receives a duplicate event, or returns an unexpected redirect.

**Expected outcome:** the local outbox remains authoritative; retries retain the immutable event ID; receiver deduplication prevents duplicate event creation; only a successful 2xx acknowledgement marks delivery complete; permanent failures are dead-lettered and observable. This behavior has a local receiver contract test but still requires validation against the actual SIEM.

### E. Audit backup substitution

**Attempt:** an attacker replaces a backup, manifest, or signing key, or an operator accidentally restores an unsigned snapshot under a signed-only policy.

**Expected outcome:** strict recovery requires the operator-selected trusted key ID and signature; the exact staged bytes are verified before atomic installation; failed validation leaves the destination unchanged. Operational controls must separately protect backup storage and signing keys and must decide whether old-but-valid snapshots are acceptable.

## 8. Production release gates

Do not grant production security approval until the accountable deployment owner records evidence for each applicable gate.

| Gate | Required evidence | Current status |
|---|---|---|
| Identity and tenant isolation | Real OIDC configuration; issuer/audience/scope review; two-tenant/two-owner negative tests; tested JWKS rotation/outage behavior | **Open — deployment configuration** |
| Vector store | Remote HTTPS Qdrant; server-side API-key enforcement; network ACL review; verified tenant/owner re-index; backup/restore test | **Open — deployment configuration** |
| Gateway and rate limiting | Deployed TLS gateway; configuration syntax check; trusted proxy/IP configuration; distributed rate limiting; upload and SSE load tests | **Open — deployment configuration** |
| Parser isolation | Target-host Bubblewrap checks; patched parser stack; threat-model decision on malware scanning, seccomp and host isolation | **Open — target host** |
| PII/security controls | Per-surface policy approval; NeMo/Presidio enablement decision; governed representative precision/recall and multilingual test results | **Open — security review and evaluation** |
| Model/provider data handling | Provider data processing/retention review; secret scope and rotation; prompt/output sink review | **Open — vendor and deployment review** |
| Audit forwarding | Real receiver authentication/schema test; durable idempotency; event retention; dead-letter/replay test; alert delivery evidence | **Open — SIEM/monitoring host** |
| Monitoring | Dedicated short-lived `security:audit:read` credential; Prometheus scrape; `promtool` validation; Alertmanager route and notification test | **Open — monitoring host** |
| Storage and recovery | Protected/encrypted volumes and off-host backups; key custody; signed backup verification; isolated target-host restore drill; measured RPO/RTO | **Open — infrastructure** |
| Multi-replica operation | Shared transactional storage and distributed coordination for conversations, audit ledger and outbox; concurrency/load test | **Open before horizontal scaling** |
| Independent security review | Threat-model challenge, abuse-case testing, documented risk acceptance, named owners and dated sign-off | **Open — owner review** |

## 9. Risk acceptance and review record

This draft does not accept risk on behalf of the product owner, data owner, security function, or deployment operator. Each open high-severity item needs a named owner, mitigation or explicit acceptance, and target date before release.

| Review role | Required decision | Reviewer / date / outcome |
|---|---|---|
| Product / system owner | Confirm scope, data classification, tenants, and deployment topology | Pending |
| Security reviewer | Challenge STRIDE scenarios, threat likelihood, and residual risk | Pending |
| Identity / platform owner | Approve OIDC, Qdrant, gateway, host, and secret controls | Pending |
| Data / privacy owner | Approve PII policy, provider data handling, retention, and deletion | Pending |
| Operations owner | Approve SIEM, monitoring, backups, restore, RPO/RTO, and incident response | Pending |

## 10. Change and reassessment triggers

Revisit this threat model when any of the following changes: new tenants or data classes; a new identity provider or claim/scope mapping; a new retriever, vector store, or embedding pipeline; model/provider changes; tool execution or autonomous agents; new document formats/parsers; changes to PII/guardrail policy; changes to audit payloads or receivers; new deployment replicas or storage backends; or a security incident that invalidates an assumption.

**Conclusion:** repository controls provide meaningful defense-in-depth, but the system is not production security-approved. The most consequential residual risks depend on real identity and vector-store configuration, untrusted document/model behavior, PII effectiveness, independently controlled audit delivery, protected recovery infrastructure, and deployment-host validation. Complete the open release gates and obtain independent review before making a production-readiness claim.
