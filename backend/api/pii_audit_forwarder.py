"""Reliable, privacy-safe forwarding of local PII audit events to a SIEM.

The local SQLite transaction is authoritative for request processing. Delivery
is asynchronous and at-least-once: the remote receiver must deduplicate using
the supplied ``Idempotency-Key`` event identifier.
"""

from __future__ import annotations

import ipaddress
import logging
import threading
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from backend.api.audit import PiiSecurityAuditEvent, SQLiteUploadAuditStore

logger = logging.getLogger(__name__)


class PiiAuditPermanentDeliveryError(RuntimeError):
    """Raised when the receiver rejects an event with a non-retryable status."""


class PiiAuditSink(Protocol):
    """Transport contract for a centralized append-only audit endpoint."""

    def send(self, event: PiiSecurityAuditEvent) -> None: ...

    def close(self) -> None: ...


def validate_pii_audit_sink_url(value: str) -> str:
    """Require HTTPS remotely; permit plain HTTP only for loopback development."""

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("PII_AUDIT_FORWARD_URL is not a valid URL") from exc
    if (
        not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.scheme not in {"http", "https"}
    ):
        raise ValueError(
            "PII_AUDIT_FORWARD_URL must be an HTTP(S) URL without embedded credentials, query, or fragment"
        )
    is_loopback = hostname.casefold() == "localhost"
    try:
        is_loopback = is_loopback or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        pass
    if parsed.scheme != "https" and not is_loopback:
        raise ValueError("Remote PII audit sinks must use HTTPS")
    if port is not None and not 1 <= port <= 65_535:
        raise ValueError("PII_AUDIT_FORWARD_URL port is out of range")
    return value


class HttpPiiAuditSink:
    """HTTP(S) JSON receiver with bearer authentication and idempotency key."""

    def __init__(
        self,
        endpoint: str,
        bearer_token: str,
        *,
        timeout_seconds: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.endpoint = validate_pii_audit_sink_url(endpoint)
        if not bearer_token or len(bearer_token) > 4_096:
            raise ValueError(
                "PII audit forward bearer token must be non-empty and bounded"
            )
        if any(
            ord(character) < 33 or ord(character) > 126 for character in bearer_token
        ):
            raise ValueError(
                "PII audit forward bearer token must be printable ASCII without spaces"
            )
        if not 0.1 <= timeout_seconds <= 60:
            raise ValueError(
                "PII audit forward timeout must be between 0.1 and 60 seconds"
            )
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )
        self._headers = {"Authorization": f"Bearer {bearer_token}"}

    def send(self, event: PiiSecurityAuditEvent) -> None:
        """Post the validated metadata event; never send source text or findings."""

        response = self._client.post(
            self.endpoint,
            json=event.model_dump(mode="json"),
            headers={
                **self._headers,
                "Content-Type": "application/json",
                "Idempotency-Key": event.event_id,
            },
        )
        if not response.is_success and response.status_code not in {
            408,
            425,
            429,
        } and response.status_code < 500:
            # Do not include the response body: receivers may echo submitted
            # metadata or internal diagnostics in an error response.
            raise PiiAuditPermanentDeliveryError(
                f"Audit receiver rejected the event with HTTP {response.status_code}"
            )
        response.raise_for_status()

    def close(self) -> None:
        self._client.close()


class PiiAuditOutboxForwarder:
    """Background outbox dispatcher with leases, bounded retries and safe logs."""

    def __init__(
        self,
        store: SQLiteUploadAuditStore,
        sink: PiiAuditSink,
        *,
        poll_interval_seconds: float = 2.0,
        batch_size: int = 25,
        lease_seconds: int = 60,
        max_attempts: int = 8,
    ) -> None:
        if not 0.1 <= poll_interval_seconds <= 300:
            raise ValueError(
                "PII audit poll interval must be between 0.1 and 300 seconds"
            )
        if not 1 <= batch_size <= 500:
            raise ValueError("PII audit batch size must be between 1 and 500")
        if not 1 <= lease_seconds <= 3_600:
            raise ValueError("PII audit lease must be between 1 and 3600 seconds")
        if not 1 <= max_attempts <= 100:
            raise ValueError("PII audit max attempts must be between 1 and 100")
        self.store = store
        self.sink = sink
        self.poll_interval_seconds = poll_interval_seconds
        self.batch_size = batch_size
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lifecycle_lock = threading.Lock()
        self._closed = False
        self._sink_closed = False

    def dispatch_once(self) -> dict[str, int]:
        """Deliver one bounded batch; failures remain in the durable local outbox."""

        events = self.store.claim_pii_audit_batch(
            limit=self.batch_size,
            lease_seconds=self.lease_seconds,
        )
        delivered = retried = dead_lettered = 0
        for index, event in enumerate(events):
            if self._stop_event.is_set():
                for unattempted in events[index:]:
                    try:
                        self.store.release_pii_audit_lease(unattempted.event_id)
                    except Exception as exc:  # noqa: BLE001 - log type only
                        logger.error(
                            "pii_audit_forwarder_lease_release_failed",
                            extra={"error_type": type(exc).__name__},
                        )
                break
            try:
                self.sink.send(event)
            except PiiAuditPermanentDeliveryError as exc:
                is_dead_lettered = self.store.mark_pii_audit_delivery_failed(
                    event.event_id,
                    error_type=type(exc).__name__,
                    max_attempts=1,
                )
                dead_lettered += int(is_dead_lettered)
                retried += int(not is_dead_lettered)
                logger.error(
                    "pii_audit_forward_permanent_rejection",
                    extra={
                        "event_id": event.event_id,
                        "error_type": type(exc).__name__,
                        "dead_lettered": is_dead_lettered,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - persist type only, never exception text
                is_dead_lettered = self.store.mark_pii_audit_delivery_failed(
                    event.event_id,
                    error_type=type(exc).__name__,
                    max_attempts=self.max_attempts,
                )
                dead_lettered += int(is_dead_lettered)
                retried += int(not is_dead_lettered)
                logger.warning(
                    "pii_audit_forward_failed",
                    extra={
                        "event_id": event.event_id,
                        "error_type": type(exc).__name__,
                        "dead_lettered": is_dead_lettered,
                    },
                )
            else:
                self.store.mark_pii_audit_delivered(event.event_id)
                delivered += 1
        return {
            "claimed": len(events),
            "delivered": delivered,
            "retried": retried,
            "dead_lettered": dead_lettered,
        }

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.dispatch_once()
            except Exception as exc:  # noqa: BLE001 - never emit event or sink payloads
                logger.error(
                    "pii_audit_forwarder_cycle_failed",
                    extra={"error_type": type(exc).__name__},
                )
            self._stop_event.wait(self.poll_interval_seconds)

    def start(self) -> None:
        """Start the worker once; queued events are drained after API startup."""

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("PII audit forwarder is closed")
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="knowledgepilot-pii-audit-forwarder",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> bool:
        """Stop the worker and close its sink only after the thread has exited.

        Returns False when an in-flight request outlives the bounded join. In
        that case the caller must keep the SQLite store open until process exit,
        because the worker may still be completing its current dispatch cycle.
        """

        with self._lifecycle_lock:
            self._closed = True
            self._stop_event.set()
            thread = self._thread

        if thread is not None:
            if thread is threading.current_thread():
                logger.critical("pii_audit_forwarder_cannot_join_itself")
                return False
            # HTTP timeouts are capped at 60 seconds. The extra margin allows
            # the active request to return and the worker to release unattempted
            # leases before dependent resources are shut down.
            thread.join(timeout=65)
            if thread.is_alive():
                logger.critical("pii_audit_forwarder_shutdown_timeout")
                return False

        with self._lifecycle_lock:
            should_close_sink = not self._sink_closed
            self._sink_closed = True
        if should_close_sink:
            self.sink.close()
        return True
