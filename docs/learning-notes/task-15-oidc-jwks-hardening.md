# Task 15 — OIDC/JWKS cache and endpoint hardening

## Risk addressed

The authentication boundary originally enabled PyJWT's individual signing-key
LRU cache (`cache_keys=True`). That cache has no time-based expiry: a key can
remain cached by `kid` until the LRU evicts it, even after the JWKS document's
own cache should have expired. This weakens key-retirement behavior and can
retain a signing key beyond the intended JWKS refresh window.

The default JWKS HTTP timeout was also 30 seconds, which could hold an API
authentication request for too long during an identity-provider outage. URL
settings required HTTPS but did not explicitly validate parsed ports or wrap
malformed IPv6/port parsing failures with a configuration error.

## Changes

- Disabled PyJWT's per-key cache (`cache_keys=False`). The JWKS-set cache remains
  enabled with its explicit 300-second TTL.
- Set an explicit 5-second JWKS HTTP timeout. Deployments may configure
  `AUTH_JWKS_TIMEOUT_SECONDS` from 1 to 30 seconds; invalid or non-integer
  values stop startup.
- Retained the 30-second unknown-`kid` refresh cooldown. This limits repeated
  forced refreshes from attacker-controlled key IDs, at the cost of a short
  propagation delay for a newly published key that was absent from a recently
  fetched set.
- Validate explicit issuer/JWKS ports, reject port 0 and out-of-range values,
  and normalize malformed IPv6/port errors into clear configuration failures.
- Preserve HTTPS-only URLs and the existing prohibition on embedded
  credentials, query strings, and fragments.
- Document key-rotation requirements: publish a key before using it, overlap
  old and new keys during rollout, and do not reuse a `kid` for new key
  material.

## Configuration

```dotenv
AUTH_JWKS_TIMEOUT_SECONDS=5
```

The default is 5 seconds; valid values are integers from 1 through 30. The
JWKS-set cache remains 300 seconds and the unknown-key refresh cooldown remains
30 seconds. Tune the request timeout using measured identity-provider latency,
not by increasing it to conceal provider outages.

## Verification

`tests/unit/api/test_security.py` verifies:

- The built-in PyJWT client receives `cache_keys=False`, `cache_jwk_set=True`,
  `lifespan=300`, the configured timeout, and `cooldown_duration=30`.
- The environment timeout defaults to 5 seconds and rejects malformed,
  non-positive, or above-maximum values.
- Issuer and JWKS URLs reject invalid ports, empty ports, ports above 65535,
  malformed IPv6 authorities, credentials, query data, and non-HTTPS schemes.

These tests validate the client configuration and settings boundary. They do
not replace an integration test against the deployment's actual identity
provider, TLS/network path, published key set, or key-rotation procedure.