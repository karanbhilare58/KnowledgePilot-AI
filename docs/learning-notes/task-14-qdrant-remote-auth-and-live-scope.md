# Task 14 — remote Qdrant authentication and live tenant-scope validation

## Remote connection policy

The API runtime now applies two rules before constructing `QdrantClient`:

- HTTP is permitted only for explicit loopback development endpoints (`localhost`, IPv4 loopback, or IPv6 loopback).
- A non-loopback Qdrant endpoint must use HTTPS and must have a non-empty `QDRANT_API_KEY`.

This closes the prior gap where a remote HTTPS endpoint could be configured without a Qdrant credential. The key is passed separately to the Qdrant client; secrets are not accepted in the URL, query string, or fragment. `QDRANT_API_KEY` remains optional for the local loopback Compose service.

This is a minimum client-side guard, not a substitute for enabling API-key enforcement on the Qdrant server, restricting network reachability, managing key rotation, or protecting backups. A remote server that does not validate the configured key is still not authenticated merely because the client sends one.

## Live Qdrant integration test

`tests/integration/test_live_qdrant_tenant_scope.py` is an opt-in integration test against a real Qdrant HTTP endpoint. It:

1. Creates a uniquely named temporary collection with a three-dimensional cosine vector.
2. Inserts two owners in tenant A, one user in tenant B, and one legacy record with no tenant/owner values.
3. Uses `TenantOwnerDocumentPolicy` to derive the filters for an owner and a tenant-wide reader.
4. Runs the project `DenseRetriever` and asserts the owner sees only their own document, while the tenant reader sees both tenant-A documents and neither the other tenant nor the legacy record.
5. Deletes only its temporary collection in a `finally` block.

Run it against local loopback Qdrant:

```bash
QDRANT_TEST_URL=http://127.0.0.1:6333 \
  .venv/bin/python -m pytest -q tests/integration/test_live_qdrant_tenant_scope.py
```

For a remote test endpoint, use HTTPS and inject `QDRANT_TEST_API_KEY` from a protected environment. The test is skipped by the regular test suite when `QDRANT_TEST_URL` is unset. It does not inspect or mutate the production application collection.

## Validation evidence

The live development endpoint was Qdrant `1.20.3`, with REST and gRPC host ports bound to `127.0.0.1` and persistent storage mounted at the repository's ignored `data/qdrant/`. Its health and readiness endpoints returned success. The live integration test used a temporary collection; owner and tenant scope assertions passed, and the temporary collection was deleted afterwards.

This verifies the Qdrant adapter and filter behavior against the running server only. It does not validate OIDC/JWKS, server-side Qdrant key enforcement, a remote TLS certificate, network segmentation, tenant re-indexing of pre-existing production data, or backup/restore procedures.