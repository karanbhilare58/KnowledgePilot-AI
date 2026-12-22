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
  environment file. Do not place secrets in this repository or in URLs.
- Re-index documents with tenant and owner metadata derived from trusted
  principals, then test access with at least two tenants and two owners.
- The application now runs document loaders in a separate parser subprocess
  with CPU (25 seconds), address-space (1,536 MiB), output-file (32 MiB),
  file-descriptor (32), and wall-clock (30 seconds) limits by default;
  provider and deployment secrets are not inherited by that process. Tune
  wall-clock, memory, and CPU limits with `DOCUMENT_PARSER_TIMEOUT_SECONDS`,
  `DOCUMENT_PARSER_MEMORY_MB`, and `DOCUMENT_PARSER_CPU_SECONDS`. This is
  process/resource isolation, not a full sandbox: it still runs as the same OS
  user and has the host's network/filesystem permissions. Before accepting
  hostile public uploads, run the worker in a hardened container or sandbox
  with a non-privileged UID, read-only root filesystem, private scratch space,
  no network, and syscall restrictions; add malware/content scanning where
  required by the deployment threat model.
- Send upload audit events to durable, access-controlled storage with retention
  and alerting; application logs alone are not a complete audit system.
- Encrypt/protect the SQLite database volume and backups. Move to shared
  transactional storage before running multiple application replicas.
- Set host firewall rules, patch the OS and Nginx, configure certificate
  renewal monitoring, and test backup restoration and incident response.
- Keep the evidence gate uncalibrated and fail-closed until representative,
  untouched answerable/unanswerable holdouts justify false-acceptance and
  false-abstention trade-offs.

Do not interpret this template or a successful `nginx -t` as a security audit.
Nginx is not installed in the development workspace, so the example must still
be syntax-tested on the target host. Have the final hostname, TLS, proxy trust,
identity-provider, storage, and tenant-isolation configuration reviewed in the
target environment.