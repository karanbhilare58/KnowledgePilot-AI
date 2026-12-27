# Production deployment boundary

This is a single-host deployment example, not a claim that the application is
production-ready by itself. The evidence gate remains fail-closed until a
representative held-out evaluation justifies a policy. Real OIDC and Qdrant
configuration, trusted document re-indexing, parser isolation or malware
scanning, durable audit storage, and protected conversation storage remain
separate deployment requirements.

## HTTPS gateway

`deploy/knowledgepilot.nginx.conf.example` is an Nginx 1.25.1+ reverse-proxy
template for a single gateway in front of a loopback-only Uvicorn process.
Before using it:

1. Replace `api.example.com` with the real API hostname in both `server` blocks
   and the certificate paths.
2. Provision and renew a trusted TLS certificate before enabling the HTTPS
   server block. The port-80 server only redirects to HTTPS.
3. Install the config in Nginx's `conf.d` directory and run `nginx -t` before
   reloading Nginx.
4. Keep Uvicorn bound to `127.0.0.1:8000`; do not publish port 8000 to the
   internet. A typical command is:

   ```bash
   .venv/bin/uvicorn backend.api.asgi:app \
     --host 127.0.0.1 --port 8000 \
     --proxy-headers --forwarded-allow-ips=127.0.0.1
   ```

The gateway applies TLS 1.2/1.3, HSTS, request-body and timeout bounds,
concurrent-connection limits, and separate IP-based request limits for
document uploads and other API traffic. The application independently applies
`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`,
`Permissions-Policy`, and `Cache-Control: no-store` to its responses. The Nginx
template deliberately does not duplicate those response headers. The upload
body limit is aligned with the application's default 10 MiB limit. Change both
limits together if `DOCUMENT_MAX_UPLOAD_BYTES` is changed.

Nginx's `limit_req`/`limit_conn` zones are shared across workers of this one
Nginx instance. They are **not** a distributed limiter across multiple gateway
hosts. The application's per-principal limits are also process-local. A
multi-gateway deployment therefore needs a shared gateway/WAF or rate-limit
service with centralized counters. This sample assumes Nginx is directly
internet-facing. When a CDN or load balancer sits in front, configure Nginx's
real-IP handling with only that provider's trusted source CIDRs before relying
on IP-based limits; never trust arbitrary client-supplied forwarded headers.
IP-based limits can also affect users behind the same NAT; tune rates using real
traffic and retain the application's authenticated per-principal checks.

The SSE location disables proxy buffering and extends read timeouts so verified
server-sent events are not held until the stream closes. Model output is still
buffered and validated by the application before the terminal answer event is
sent.

## Required deployment controls not provided by this template

- Configure `AUTH_JWKS_URL`, `AUTH_ISSUER`, `AUTH_AUDIENCE`, and `QDRANT_URL`
  with the actual provider/service values through a secret manager or protected
  environment file. Remote Qdrant endpoints must use HTTPS and set
  `QDRANT_API_KEY`; only loopback development endpoints may omit the key. Do not
  place secrets in this repository or in URLs.
- The OIDC verifier uses a 5-second JWKS HTTP timeout by default; tune it with
  `AUTH_JWKS_TIMEOUT_SECONDS` only when the identity provider's measured network
  behavior requires it. The accepted range is 1–30 seconds. PyJWT's JWKS-set
  cache has a 300-second TTL, while its per-key cache is disabled so an
  individual `kid` cannot retain a retired public key beyond the JWKS-set TTL.
  Unknown-key refreshes have a 30-second cooldown to limit refresh abuse. When
  rotating keys, publish the new key before signing with it and overlap old and
  new keys for at least the JWKS cache/cooldown window. Do not replace key
  material while reusing the same `kid`.
- The configured issuer and JWKS URLs must be HTTPS URLs without embedded
  credentials or query/fragment data. Explicit ports are validated and must
  be between 1 and 65535; malformed IPv6 authorities and invalid ports are
  rejected before the API creates its authentication client.
- Re-index documents with tenant and owner metadata derived from trusted
  principals, then test access with at least two tenants and two owners.
- Install Bubblewrap (`bwrap`) on the API host and ensure unprivileged user
  namespaces are available (on Ubuntu/Debian: `sudo apt-get install bubblewrap`).
  Verify it with `bwrap --version`. Each document parser now runs in a Bubblewrap
  namespace sandbox: UID/GID 65534, all Linux capabilities dropped,
  network/IPC/PID/UTS/cgroup namespaces unshared, nested user namespaces
  disabled, read-only mounts for the Python runtime and parser code, no mount of
  the application root or `.env`, read-only input, and a dedicated writable
  output directory. A 32 MiB private `/tmp` is created for the worker.
- The worker also has CPU (25 seconds), address-space (1,536 MiB), output-file
  (32 MiB), file-descriptor (32), process-count (16), and wall-clock (30 seconds)
  limits by default. Provider and deployment secrets are not inherited. Tune
  wall-clock, memory, CPU, and result-size limits with
  `DOCUMENT_PARSER_TIMEOUT_SECONDS`, `DOCUMENT_PARSER_MEMORY_MB`,
  `DOCUMENT_PARSER_CPU_SECONDS`, and `DOCUMENT_PARSER_MAX_OUTPUT_BYTES`.
  Uploads fail closed if Bubblewrap is unavailable or the sandbox cannot start.
- Bubblewrap is a Linux namespace/filesystem sandbox, not a VM: it shares the
  host kernel and this configuration does not add a custom seccomp syscall
  filter. Keep the host patched and retain the API process's separate service
  account. Add malware/content scanning where required by the deployment threat
  model.
- The API runtime writes authenticated upload-attempt and outcome events to a dedicated SQLite
  ledger at `UPLOAD_AUDIT_DB_PATH` (default
  `data/audit/upload_audit.sqlite3`). It creates a private 0700 directory and a
  0600 database file, commits synchronously, and removes records older than
  `UPLOAD_AUDIT_RETENTION_DAYS` (default 365) when the API starts. Attempts are
  committed before upload processing; outcomes are appended after the response
  is produced. Events contain the request ID, tenant/owner IDs, event type,
  status, and indexing summary, but not filenames, document contents, tokens,
  or exception text. Keep this database on a protected persistent volume and
  include it in monitored backups. If the initial audit write fails, upload
  processing is rejected with 503. Each API response includes its correlation
  ID in `X-Request-ID`. Outcome-write failures are sent to the application
  logger because the attempted event is already durable.
- This SQLite ledger is single-host and is not tamper-resistant against host
  administrators. Forward events to centralized, access-controlled append-only
  storage/SIEM with retention, alerting, and independent backups for a
  multi-host or compliance-sensitive deployment; application logs alone are
  not a complete audit system.
- Optional PII alert forwarding is available through `PII_AUDIT_FORWARD_URL`
  and `PII_AUDIT_FORWARD_BEARER_TOKEN`. Configure the receiver through a secret
  manager or protected environment file; remote endpoints must use HTTPS, and
  HTTP is accepted only for loopback development. The API commits each PII alert
  and its metadata-only outbox row in the same local SQLite transaction. A
  background dispatcher sends bounded JSON batches with bearer authentication
  and an `Idempotency-Key` equal to the immutable event ID. The receiver must
  deduplicate that key: delivery is **at least once**, not exactly once. Only a
  successful 2xx response marks an event delivered. Transport failures, HTTP
  408/425/429 and 5xx responses use bounded exponential backoff; other non-2xx
  responses (including authentication/authorization/contract rejections and
  redirects) are dead-lettered immediately. The outbox retains only a sanitized
  error type, never the receiver response body. Retryable failures are
  eventually dead-lettered after `PII_AUDIT_FORWARD_MAX_ATTEMPTS`. Operators can read aggregate delivery
  counters from `GET /v1/admin/security-audit/delivery`; the caller must have the
  dedicated `security:audit:read` JWT scope. The response contains counts,
  oldest pending/dead-letter ages, retry-ready count, expired leases, time since
  last successful delivery, and a `forwarding_configured` flag only—not event IDs,
  tenant/owner identifiers or PII metadata. `/metrics/security-audit` exposes the
  same low-cardinality signals in Prometheus text exposition format and uses the
  same bearer scope. Configure the scraper with a dedicated short-lived bearer
  credential whose JWT carries `security:audit:read`; do not embed secrets in
  scrape URLs or commit them to the repository. Alert on any dead-letter event,
  expired lease, sustained pending-age growth, or unexpected absence of successful
  delivery. The local event remains authoritative
  even while the remote endpoint is unavailable. Do not put matched PII, source
  text, redacted text, or credentials in the receiver payload. The payload
  contains request/tenant/owner/resource identifiers, processing surface,
  alert/entity counts, entity categories, event ID and timestamp. Outbox cleanup
  removes only delivered or dead-lettered rows after the retention window;
  pending rows are preserved so cleanup cannot silently discard an alert that
  has not reached the receiver. Pending rows can therefore outlive the nominal
  retention period while the receiver is unavailable.
- After resolving a permanent receiver rejection, an operator can redrive one
  event or all dead-lettered events using the maintenance CLI. The command first
  verifies that the existing database is private, readable, integral and has
  the required schema; it refuses a missing or mistyped database path and
  requires `--confirm`. Prefer a single-event redrive after checking the cause:

  ```bash
  .venv/bin/python -m backend.api.audit_db_maintenance redrive \
    --database "$SOURCE_DB" --event-id "$EVENT_ID" --confirm
  ```

  Use `--all-dead-lettered --confirm` only after confirming the receiver is
  healthy and the rejection cause is resolved. Redrive preserves event IDs and
  payloads, so receiver-side idempotency remains mandatory. It only requeues
  events; the background dispatcher performs the delivery.
- The dispatcher runs inside each API process and leases outbox rows to avoid
  concurrent workers sending the same item under normal operation. Lease expiry
  and process crashes can still cause duplicate delivery, so receiver-side
  idempotency is mandatory. Do not put multiple production replicas on a shared
  SQLite/NFS file and assume it is a distributed transactional database; move
  the audit ledger and outbox to shared transactional storage before multi-host
  deployment. Provision one forwarder per replica only when each replica uses a
  supported shared outbox/lease implementation. The configured lease must be
  at least ceil(timeout_seconds * batch_size) + 5 seconds; the example defaults
  (5-second request timeout, batch size 25) use a 180-second lease. HTTP client
  timeouts apply to network phases rather than providing a strict end-to-end
  wall-clock deadline, so lease expiry can still cause duplicate sends.
  Receiver-side idempotency remains mandatory. During shutdown, the API keeps
  the audit database open if the forwarding thread does not exit within its
  bounded join; the process supervisor should still enforce a shutdown deadline.
- Encrypt/protect the SQLite database volume and backups. Move to shared
  transactional storage before running multiple application replicas.
- Set host firewall rules, patch the OS and Nginx, configure certificate
  renewal monitoring, and test backup restoration and incident response.
- Keep the evidence gate uncalibrated and fail-closed until representative,
  untouched answerable/unanswerable holdouts justify false-acceptance and
  false-abstention trade-offs.

## Audit database backup and restore

The audit database contains request, tenant, owner and resource identifiers as
well as PII alert categories. Treat the database and every backup as
confidential security data. Store backups on an encrypted, access-controlled
volume or backup service; retain an independent off-host copy. The application
database directory and database file must remain owner-only (`0700` and
`0600`). The maintenance command enforces these modes and rejects symlinks,
non-regular files, malformed databases and incomplete audit schemas.

Create backups through SQLite's online backup API. Do not use `cp` against a
live SQLite database: the backup API produces a consistent snapshot and the
command writes a private temporary file, checks `PRAGMA integrity_check`, then
atomically installs the finished backup. The destination must not already
exist unless `--replace` is deliberately supplied.

```bash
umask 077
BACKUP_ROOT=/mnt/encrypted-backups/knowledgepilot
MANIFEST_ROOT=/mnt/restricted-audit-manifests/knowledgepilot
install -d -m 0700 "$BACKUP_ROOT" "$MANIFEST_ROOT"
BACKUP_FILE="$BACKUP_ROOT/audit-$(date -u +%Y%m%dT%H%M%SZ).sqlite3"
MANIFEST_FILE="$MANIFEST_ROOT/$(basename "$BACKUP_FILE").manifest.json"
SOURCE_DB="${UPLOAD_AUDIT_DB_PATH:-data/audit/upload_audit.sqlite3}"

.venv/bin/python -m backend.api.audit_db_maintenance backup \
  --source "$SOURCE_DB" --destination "$BACKUP_FILE"
.venv/bin/python -m backend.api.audit_db_maintenance manifest \
  --database "$BACKUP_FILE" --manifest "$MANIFEST_FILE"
.venv/bin/python -m backend.api.audit_db_maintenance verify \
  --database "$BACKUP_FILE" --manifest "$MANIFEST_FILE"
```

Run the command as an identity that can read the source database and write to
the encrypted backup mount. The output contains table row counts only; it does
not print audit event contents. A successful verification establishes SQLite
integrity and the presence of the three required tables/column sets. It does
not prove that the backup was copied off-host, encrypted by the storage layer,
or retained according to policy. A checksum-only manifest is not a digital
signature: an attacker who can modify both files can recompute the digest.
Store manifests separately under immutable/off-host access controls, or create
an Ed25519-signed manifest when the deployment has a trusted signing key.

For signed manifests, keep the private key outside the backup and manifest
locations. The current implementation expects an unencrypted PEM file under an
owner-only (`0700`) directory with file mode `0600`; protect it with a secret
manager and prefer a KMS/HSM signing service where required. Create a key pair
with OpenSSL (run as the backup service identity):

```bash
umask 077
KEY_ROOT=/mnt/restricted-audit-keys/knowledgepilot
install -d -m 0700 "$KEY_ROOT"
openssl genpkey -algorithm ED25519 -out "$KEY_ROOT/audit-manifest-private.pem"
openssl pkey -in "$KEY_ROOT/audit-manifest-private.pem" -pubout \
  -out "$KEY_ROOT/audit-manifest-public.pem"
chmod 0600 "$KEY_ROOT/audit-manifest-private.pem" \
  "$KEY_ROOT/audit-manifest-public.pem"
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

A signed manifest is rejected unless verification is given a trusted public
key and the expected key ID. The key ID is included in the signature. Verification
accepts either the direct `--public-key` file or an owner-only keyring directory
through `--trusted-key-dir`. The keyring contains one regular, non-symlink file
per key, named `<key-id>.pub.pem`; the directory must be mode `0700` and each key
file mode `0600`. The expected `--key-id` is still supplied by the operator, so
the manifest cannot select its own trust anchor. Restore accepts the same key
options alongside `--manifest`. It stages a byte-for-byte copy in a private
temporary directory, verifies that exact staged file against the checksum and
signature, and only then atomically installs it. A failed verification leaves
an existing destination unchanged.

For rotation, add a new public key to the keyring before signing new manifests,
keep prior public keys for the maximum backup recovery window, and choose the
matching expected key ID when verifying an older backup. Removing a public key
file revokes it for subsequent verification; a missing key fails closed without
trying another key. This file-based allowlist does not provide KMS/HSM integration,
rotation automation, encrypted backup storage, off-host replication or immutable
retention. Use a managed key service and a separately tested key-revocation
procedure where those controls are required.

For a restore drill or recovery, stop every API process using the database and
confirm every outbox worker has exited before replacing the live file. Preserve
the current database separately before recovery when it is still readable.
Verify the selected backup, then use the restore command below. It checks the
backup integrity/schema, rejects destination `-wal`, `-shm` and `-journal`
sidecars, stages a private byte-for-byte copy, verifies the staged artifact and
atomically installs those exact bytes. For signed backups, the restore command
must use the trusted public key and expected key ID. Add `--require-signature`
to make the signed-only policy explicit and reject checksum-only manifests.
Existing destinations require `--replace`; the CLI also requires
`--confirm-offline` as an explicit operator acknowledgement:

```bash
.venv/bin/python -m backend.api.audit_db_maintenance restore \
  --backup "$BACKUP_FILE" \
  --manifest "$MANIFEST_FILE" \
  --public-key "$KEY_ROOT/audit-manifest-public.pem" \
  --key-id "$KEY_ID" --require-signature \
  --destination "$SOURCE_DB" \
  --replace --confirm-offline
```

The command cannot prove that no other process has the database open. The
`--confirm-offline` flag is an operator assertion, not process discovery or a
lock. Do not run restore until all API and audit-forwarder processes are stopped.
After restore, verify the aggregate audit delivery endpoint, confirm pending and
dead-letter counts, and verify that the receiver is accepting events. Never
restore over an active SQLite database or copy only one of its internal tables.

A restore rolls the local ledger and outbox back to the backup point. Events
successfully delivered after that point may be sent again after recovery;
receiver-side `Idempotency-Key` retention must therefore outlive the maximum
backup/restore replay window. A valid SQLite backup is not proof of SIEM
completeness. Perform periodic restore drills against an isolated target and
record measured recovery-point and recovery-time objectives. Do not claim
backup coverage or restore readiness until an actual off-host restore has
been exercised.

### Prometheus scrape and alert rules

The API's Prometheus endpoint is protected by the same bearer JWT as the JSON
status endpoint. Provision a dedicated token whose verified claims include
`security:audit:read`; store the complete token in a file readable only by the
Prometheus service account. Do not place it in a URL, a world-readable config,
or source control.

Example scrape job (replace the host and credential path):

```yaml
scrape_configs:
  - job_name: knowledgepilot-security-audit
    scheme: https
    metrics_path: /metrics/security-audit
    scrape_interval: 30s
    static_configs:
      - targets: ["api.example.com"]
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/secrets/knowledgepilot-audit.jwt
```

Prometheus supports bearer credentials loaded from a protected credentials file:
[Prometheus HTTP configuration reference](https://prometheus.io/docs/prometheus/latest/configuration/configuration/).
Validate the final configuration with `promtool check config` on the monitoring
host. The application emits `-1` for
`knowledgepilot_pii_audit_seconds_since_last_successful_delivery` when no
successful delivery has ever been recorded.

Example alert rules:

```yaml
groups:
  - name: knowledgepilot-pii-audit
    rules:
      - alert: KnowledgePilotPiiAuditDeadLetter
        expr: knowledgepilot_pii_audit_outbox_events{state="dead_lettered"} > 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: PII audit events are dead-lettered
          description: Inspect the audit outbox and receiver availability.

      - alert: KnowledgePilotPiiAuditExpiredLease
        expr: knowledgepilot_pii_audit_expired_leases > 0
        for: 2m
        labels:
          severity: warning
        annotations:
          summary: PII audit delivery leases have expired
          description: Check dispatcher health and receiver latency.

      - alert: KnowledgePilotPiiAuditBacklogAge
        expr: knowledgepilot_pii_audit_forwarding_configured == 1 and knowledgepilot_pii_audit_oldest_pending_age_seconds > 300
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: PII audit backlog is aging
          description: Pending audit events are older than the example five-minute threshold.

      - alert: KnowledgePilotPiiAuditDeliveryStalled
        expr: knowledgepilot_pii_audit_forwarding_configured == 1 and knowledgepilot_pii_audit_outbox_events{state="pending"} > 0 and (knowledgepilot_pii_audit_seconds_since_last_successful_delivery == -1 or knowledgepilot_pii_audit_seconds_since_last_successful_delivery > 600)
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: PII audit forwarding has no recent successful delivery
          description: Pending events exist without a recent 2xx receiver acknowledgement.
```

These thresholds are operational starting points, not service-level objectives.
Tune them to the receiver's availability, expected event volume and required
audit-delivery latency. Route critical alerts to an owned on-call destination;
a Prometheus rule without Alertmanager routing does not notify an operator.

## Live Qdrant integration check

The optional integration test exercises the project `DenseRetriever` against a
real Qdrant server. It creates a uniquely named temporary collection, inserts
two tenants plus an unscoped legacy record, checks owner and tenant-reader
authorization filters, and deletes the collection in a `finally` block. It
does not touch the configured application collection.

```bash
QDRANT_TEST_URL=http://127.0.0.1:6333 \
  .venv/bin/python -m pytest -q tests/integration/test_live_qdrant_tenant_scope.py
```

For remote Qdrant, use an HTTPS URL and provide `QDRANT_TEST_API_KEY` through a
protected shell environment. Without `QDRANT_TEST_URL`, the integration test is
skipped during the normal offline unit-test run. Passing this test validates
the server adapter and filters, not the deployment's network policy, identity
provider, key rotation, backup, or restore configuration.

Do not interpret this template or a successful `nginx -t` as a security audit.
Nginx is not installed in the development workspace, so the example must still
be syntax-tested on the target host. Have the final hostname, TLS, proxy trust,
identity-provider, storage, and tenant-isolation configuration reviewed in the
target environment.