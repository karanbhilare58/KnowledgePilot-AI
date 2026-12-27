"""Exercise the real HTTP forwarder against a loopback SIEM-contract fixture.

The fixture persists an event before intentionally dropping its first response,
then acknowledges the retry as a duplicate. This tests at-least-once delivery
and receiver-side idempotency without relying on an external SIEM account.
"""

from __future__ import annotations

import json
import socket
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from backend.api.audit import PiiSecurityAuditEvent, SQLiteUploadAuditStore
from backend.api.pii_audit_forwarder import (
    HttpPiiAuditSink,
    PiiAuditOutboxForwarder,
    PiiAuditPermanentDeliveryError,
)


class IdempotentAuditReceiver(ThreadingHTTPServer):
    """Loopback-only receiver that simulates durable idempotency-key storage."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, bearer_token: str) -> None:
        self.bearer_token = bearer_token
        self.attempts: list[dict[str, Any]] = []
        self.accepted_events: dict[str, dict[str, Any]] = {}
        self.duplicate_attempts = 0
        self.lock = threading.Lock()

        receiver = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                content_length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(content_length)
                try:
                    payload = json.loads(body)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self.send_error(400)
                    return

                idempotency_key = self.headers.get("Idempotency-Key", "")
                authorization = self.headers.get("Authorization", "")
                with receiver.lock:
                    receiver.attempts.append(
                        {
                            "idempotency_key": idempotency_key,
                            "authorization": authorization,
                            "content_type": self.headers.get("Content-Type", ""),
                            "payload": payload,
                        }
                    )

                    if authorization != f"Bearer {receiver.bearer_token}":
                        status = 401
                    elif not idempotency_key or payload.get("event_id") != idempotency_key:
                        status = 400
                    else:
                        # Simulate a receiver that has durably accepted the
                        # event but whose first acknowledgement is lost.
                        accepted_payload = receiver.accepted_events.get(idempotency_key)
                        if accepted_payload is None:
                            receiver.accepted_events[idempotency_key] = payload
                            status = 202
                        elif accepted_payload == payload:
                            receiver.duplicate_attempts += 1
                            status = 200
                        else:
                            status = 409
                    drop_acknowledgement = status == 202 and len(receiver.attempts) == 1

                if drop_acknowledgement:
                    self.close_connection = True
                    try:
                        self.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    self.connection.close()
                    return

                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, _format: str, *_args: object) -> None:
                return

        super().__init__(("127.0.0.1", 0), Handler)


def test_real_http_delivery_recovers_after_process_crash_and_receiver_deduplicates(
    tmp_path,
):
    bearer_token = "integration-only-audit-token"
    receiver = IdempotentAuditReceiver(bearer_token)
    receiver_thread = threading.Thread(target=receiver.serve_forever, daemon=True)
    receiver_thread.start()

    database = tmp_path / "audit" / "events.sqlite3"
    store = SQLiteUploadAuditStore(database)
    event = PiiSecurityAuditEvent(
        request_id="request-integration-1",
        tenant_id="tenant-integration-1",
        owner_id="owner-integration-1",
        surface="generated_output",
        resource_type="conversation_turn",
        resource_id="conversation-integration-1",
        alert_count=1,
        entity_count=2,
        entity_types=["EMAIL_ADDRESS", "PHONE_NUMBER"],
    )
    store.append_pii_alert(event)

    endpoint = f"http://127.0.0.1:{receiver.server_port}/v1/audit/events"
    sink = HttpPiiAuditSink(endpoint, bearer_token, timeout_seconds=2)
    restarted_forwarder = None

    try:
        # Simulate the worker's final action before a process dies: SQLite has
        # leased the row and the receiver accepts it, but the acknowledgement
        # is lost before the sender can persist a delivery result.
        claimed = store.claim_pii_audit_batch(limit=1, lease_seconds=10)
        assert [item.event_id for item in claimed] == [event.event_id]
        lost_acknowledgement: httpx.TransportError | None = None
        try:
            sink.send(claimed[0])
        except httpx.TransportError as exc:
            lost_acknowledgement = exc
        else:
            raise AssertionError("Receiver fixture should drop the first acknowledgement")
        assert lost_acknowledgement is not None

        with receiver.lock:
            assert len(receiver.accepted_events) == 1
            assert event.event_id in receiver.accepted_events
            assert len(receiver.attempts) == 1

        # Closing without marking failed/delivered models abrupt process
        # termination. Backdate the lease below to simulate its expiry without
        # adding a real ten-second sleep to the integration test.
        sink.close()
        store.close()
        store = SQLiteUploadAuditStore(database)
        with store._lock:
            store._connection.execute(
                "UPDATE pii_audit_outbox SET next_attempt_at = ?, locked_until = ? "
                "WHERE event_id = ?",
                (
                    (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
                    (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
                    event.event_id,
                ),
            )

        restarted_sink = HttpPiiAuditSink(endpoint, bearer_token, timeout_seconds=2)
        restarted_forwarder = PiiAuditOutboxForwarder(
            store, restarted_sink, batch_size=1, lease_seconds=10, max_attempts=3
        )
        recovered = restarted_forwarder.dispatch_once()
        assert recovered == {
            "claimed": 1,
            "delivered": 1,
            "retried": 0,
            "dead_lettered": 0,
        }

        with receiver.lock:
            attempts = list(receiver.attempts)
            accepted_events = dict(receiver.accepted_events)
            duplicate_attempts = receiver.duplicate_attempts

        assert len(attempts) == 2
        assert len(accepted_events) == 1
        assert duplicate_attempts == 1
        assert list(accepted_events) == [event.event_id]
        assert [attempt["idempotency_key"] for attempt in attempts] == [
            event.event_id,
            event.event_id,
        ]
        assert all(
            attempt["authorization"] == f"Bearer {bearer_token}"
            for attempt in attempts
        )
        assert all(attempt["content_type"] == "application/json" for attempt in attempts)
        assert attempts[0]["payload"] == attempts[1]["payload"]
        assert set(attempts[0]["payload"]) == {
            "event_id",
            "occurred_at",
            "request_id",
            "tenant_id",
            "owner_id",
            "surface",
            "resource_type",
            "resource_id",
            "alert_count",
            "entity_count",
            "entity_types",
        }
        assert store.pii_audit_delivery_stats()["delivered"] == 1
        assert store.pii_audit_delivery_stats()["pending"] == 0
    finally:
        if restarted_forwarder is not None:
            restarted_forwarder.stop()
        sink.close()
        store.close()
        receiver.shutdown()
        receiver.server_close()
        receiver_thread.join(timeout=2)


def test_real_http_authentication_rejection_is_dead_lettered(tmp_path):
    expected_token = "integration-only-audit-token"
    receiver = IdempotentAuditReceiver(expected_token)
    receiver_thread = threading.Thread(target=receiver.serve_forever, daemon=True)
    receiver_thread.start()

    database = tmp_path / "audit" / "events.sqlite3"
    store = SQLiteUploadAuditStore(database)
    event = PiiSecurityAuditEvent(
        request_id="request-auth-rejection",
        tenant_id="tenant-integration-2",
        owner_id="owner-integration-2",
        surface="generated_output",
        resource_type="conversation_turn",
        resource_id="conversation-auth-rejection",
        alert_count=1,
        entity_count=1,
        entity_types=["EMAIL_ADDRESS"],
    )
    store.append_pii_alert(event)
    endpoint = f"http://127.0.0.1:{receiver.server_port}/v1/audit/events"
    sink = HttpPiiAuditSink(endpoint, "incorrect-token", timeout_seconds=2)
    forwarder = PiiAuditOutboxForwarder(store, sink, max_attempts=8)

    try:
        result = forwarder.dispatch_once()

        assert result == {
            "claimed": 1,
            "delivered": 0,
            "retried": 0,
            "dead_lettered": 1,
        }
        with receiver.lock:
            assert len(receiver.attempts) == 1
            assert receiver.attempts[0]["authorization"] == "Bearer incorrect-token"
            assert receiver.accepted_events == {}
        row = store._connection.execute(
            "SELECT attempts, last_error_type, dead_lettered_at "
            "FROM pii_audit_outbox WHERE event_id = ?",
            (event.event_id,),
        ).fetchone()
        assert row[0] == 1
        assert row[1] == PiiAuditPermanentDeliveryError.__name__
        assert row[2] is not None
        assert store.pii_audit_delivery_stats()["dead_lettered"] == 1
        assert store.pii_audit_delivery_stats()["pending"] == 0
    finally:
        forwarder.stop()
        store.close()
        receiver.shutdown()
        receiver.server_close()
        receiver_thread.join(timeout=2)


def test_receiver_rejects_reusing_idempotency_key_with_changed_payload():
    bearer_token = "integration-only-audit-token"
    receiver = IdempotentAuditReceiver(bearer_token)
    receiver_thread = threading.Thread(target=receiver.serve_forever, daemon=True)
    receiver_thread.start()
    endpoint = f"http://127.0.0.1:{receiver.server_port}/v1/audit/events"
    sink = HttpPiiAuditSink(endpoint, bearer_token, timeout_seconds=2)
    event = PiiSecurityAuditEvent(
        request_id="request-idempotency-conflict",
        tenant_id="tenant-integration-3",
        owner_id="owner-integration-3",
        surface="generated_output",
        resource_type="conversation_turn",
        resource_id="conversation-idempotency-conflict",
        alert_count=1,
        entity_count=1,
        entity_types=["EMAIL_ADDRESS"],
    )

    try:
        with pytest.raises(httpx.TransportError):
            sink.send(event)

        changed_event = event.model_copy(update={"entity_types": ["NATIONAL_ID"]})
        with pytest.raises(PiiAuditPermanentDeliveryError, match="HTTP 409") as error:
            sink.send(changed_event)

        assert "receiver body" not in str(error.value)
        with receiver.lock:
            assert len(receiver.attempts) == 2
            assert len(receiver.accepted_events) == 1
            assert receiver.duplicate_attempts == 0
            assert receiver.attempts[0]["idempotency_key"] == event.event_id
            assert receiver.attempts[1]["idempotency_key"] == event.event_id
            assert (
                receiver.accepted_events[event.event_id]["entity_types"]
                == ["EMAIL_ADDRESS"]
            )
    finally:
        sink.close()
        receiver.shutdown()
        receiver.server_close()
        receiver_thread.join(timeout=2)