"""Tests for durable PII audit outbox delivery and HTTPS forwarding."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from backend.api.audit import PiiSecurityAuditEvent, SQLiteUploadAuditStore
from backend.api.pii_audit_forwarder import (
    HttpPiiAuditSink,
    PiiAuditOutboxForwarder,
    PiiAuditPermanentDeliveryError,
    validate_pii_audit_sink_url,
)


def make_event(*, tenant_id: str = "tenant-private-1") -> PiiSecurityAuditEvent:
    return PiiSecurityAuditEvent(
        request_id="request-1",
        tenant_id=tenant_id,
        owner_id="owner-private-1",
        surface="user_input",
        resource_type="conversation_turn",
        resource_id="conversation-1",
        alert_count=1,
        entity_count=2,
        entity_types=["EMAIL_ADDRESS", "PHONE_NUMBER"],
    )


class RecordingSink:
    def __init__(self, *, failures: int = 0) -> None:
        self.failures = failures
        self.events: list[PiiSecurityAuditEvent] = []
        self.closed = False

    def send(self, event: PiiSecurityAuditEvent) -> None:
        if self.failures:
            self.failures -= 1
            raise RuntimeError("simulated transport failure")
        self.events.append(event)

    def close(self) -> None:
        self.closed = True


def test_append_pii_alert_atomically_writes_local_event_and_outbox(tmp_path):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    event = make_event()

    store.append_pii_alert(event)

    local_count = store._connection.execute(
        "SELECT COUNT(*) FROM pii_security_audit_events"
    ).fetchone()[0]
    row = store._connection.execute(
        "SELECT event_id, payload_json, attempts, delivered_at FROM pii_audit_outbox"
    ).fetchone()
    assert local_count == 1
    assert row[0] == event.event_id
    assert row[2:] == (0, None)
    payload = json.loads(row[1])
    assert payload["entity_types"] == ["EMAIL_ADDRESS", "PHONE_NUMBER"]
    assert "matched_value" not in row[1]
    assert "source_text" not in row[1]
    assert "contact@example.com" not in row[1]
    stats = store.pii_audit_delivery_stats()
    assert stats["total"] == 1
    assert stats["delivered"] == 0
    assert stats["dead_lettered"] == 0
    assert stats["pending"] == 1
    assert stats["leased"] == 0
    assert stats["oldest_pending_age_seconds"] >= 0
    assert stats["oldest_dead_letter_age_seconds"] == 0
    assert stats["seconds_since_last_successful_delivery"] is None
    assert stats["retry_ready"] == 1
    assert stats["expired_leases"] == 0
    store.close()


def test_delivery_stats_include_backlog_age_retry_readiness_and_dead_letters(
    tmp_path,
):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    pending = make_event()
    dead_lettered = make_event()
    delivered = make_event()
    store.append_pii_alert(pending)
    store.append_pii_alert(dead_lettered)
    store.append_pii_alert(delivered)

    now = datetime.now(UTC)
    store._connection.execute(
        "UPDATE pii_audit_outbox SET occurred_at = ?, next_attempt_at = ? "
        "WHERE event_id = ?",
        (
            (now - timedelta(hours=2)).isoformat(),
            (now - timedelta(seconds=2)).isoformat(),
            dead_lettered.event_id,
        ),
    )
    store._connection.execute(
        "UPDATE pii_audit_outbox SET occurred_at = ?, next_attempt_at = ?, "
        "locked_until = ? WHERE event_id = ?",
        (
            (now - timedelta(hours=1)).isoformat(),
            (now - timedelta(seconds=2)).isoformat(),
            (now - timedelta(seconds=1)).isoformat(),
            pending.event_id,
        ),
    )
    claimed_dead = store.claim_pii_audit_batch(limit=1, lease_seconds=120)
    dead_event = next(
        item for item in claimed_dead if item.event_id == dead_lettered.event_id
    )
    store.mark_pii_audit_delivery_failed(
        dead_event.event_id, error_type="RuntimeError", max_attempts=1
    )
    store._connection.execute(
        "UPDATE pii_audit_outbox SET dead_lettered_at = ? WHERE event_id = ?",
        ((now - timedelta(minutes=2)).isoformat(), dead_lettered.event_id),
    )
    store._connection.execute(
        "UPDATE pii_audit_outbox SET next_attempt_at = ? WHERE event_id = ?",
        ((now + timedelta(hours=1)).isoformat(), pending.event_id),
    )

    claimed_delivered = store.claim_pii_audit_batch(limit=1, lease_seconds=120)
    delivered_event = next(
        item for item in claimed_delivered if item.event_id == delivered.event_id
    )
    store.mark_pii_audit_delivered(delivered_event.event_id)
    store._connection.execute(
        "UPDATE pii_audit_outbox SET delivered_at = ? WHERE event_id = ?",
        ((now - timedelta(seconds=90)).isoformat(), delivered.event_id),
    )
    store._connection.execute(
        "UPDATE pii_audit_outbox SET next_attempt_at = ? WHERE event_id = ?",
        ((now - timedelta(seconds=2)).isoformat(), pending.event_id),
    )

    stats = store.pii_audit_delivery_stats()

    assert stats["total"] == 3
    assert stats["pending"] == 1
    assert stats["delivered"] == 1
    assert stats["dead_lettered"] == 1
    assert stats["oldest_pending_age_seconds"] >= 3_590
    assert stats["oldest_dead_letter_age_seconds"] >= 110
    assert stats["seconds_since_last_successful_delivery"] >= 80
    assert stats["retry_ready"] == 1
    assert stats["expired_leases"] == 1
    store.close()


def test_cleanup_retains_old_pending_outbox_events(tmp_path):
    store = SQLiteUploadAuditStore(
        tmp_path / "audit" / "events.sqlite3", retention_days=30
    )
    old_timestamp = datetime.now(UTC) - timedelta(days=45)
    pending = make_event().model_copy(update={"occurred_at": old_timestamp})
    delivered = make_event().model_copy(update={"occurred_at": old_timestamp})
    store.append_pii_alert(pending)
    store.append_pii_alert(delivered)
    store.mark_pii_audit_delivered(delivered.event_id)

    store.cleanup_expired()

    rows = store._connection.execute(
        "SELECT event_id, delivered_at FROM pii_audit_outbox"
    ).fetchall()
    assert rows == [(pending.event_id, None)]
    assert (
        store._connection.execute(
            "SELECT COUNT(*) FROM pii_security_audit_events"
        ).fetchone()[0]
        == 0
    )
    assert store.pii_audit_delivery_stats()["pending"] == 1
    store.close()


def test_releasing_unattempted_lease_does_not_consume_retry_attempt(tmp_path):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    event = make_event()
    store.append_pii_alert(event)

    claimed = store.claim_pii_audit_batch(limit=1, lease_seconds=120)
    assert [item.event_id for item in claimed] == [event.event_id]
    store.release_pii_audit_lease(event.event_id)

    row = store._connection.execute(
        "SELECT attempts, locked_until FROM pii_audit_outbox WHERE event_id = ?",
        (event.event_id,),
    ).fetchone()
    assert row == (0, None)
    assert store.pii_audit_delivery_stats()["leased"] == 0
    store.close()


def test_local_event_and_outbox_roll_back_together_on_outbox_failure(tmp_path):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    store._connection.execute(
        """
        CREATE TRIGGER reject_pii_outbox BEFORE INSERT ON pii_audit_outbox
        BEGIN SELECT RAISE(ABORT, 'simulated outbox failure'); END
        """
    )

    with pytest.raises(sqlite3.IntegrityError):
        store.append_pii_alert(make_event())

    assert (
        store._connection.execute(
            "SELECT COUNT(*) FROM pii_security_audit_events"
        ).fetchone()[0]
        == 0
    )
    assert (
        store._connection.execute("SELECT COUNT(*) FROM pii_audit_outbox").fetchone()[0]
        == 0
    )
    store.close()


def test_dispatcher_delivers_once_and_marks_outbox_acknowledged(tmp_path):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    event = make_event()
    store.append_pii_alert(event)
    sink = RecordingSink()
    dispatcher = PiiAuditOutboxForwarder(store, sink)

    result = dispatcher.dispatch_once()

    assert result == {"claimed": 1, "delivered": 1, "retried": 0, "dead_lettered": 0}
    assert sink.events == [event]
    assert dispatcher.dispatch_once()["claimed"] == 0
    assert store.pii_audit_delivery_stats()["delivered"] == 1
    dispatcher.stop()
    assert sink.closed is True
    store.close()


def test_stop_keeps_sink_open_until_worker_thread_exits(tmp_path):
    class StuckThread:
        alive = True

        def join(self, timeout):
            assert timeout == 65

        def is_alive(self):
            return self.alive

    sink = RecordingSink()
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    dispatcher = PiiAuditOutboxForwarder(store, sink)
    worker = StuckThread()
    dispatcher._thread = worker

    assert dispatcher.stop() is False
    assert sink.closed is False

    worker.alive = False
    assert dispatcher.stop() is True
    assert sink.closed is True
    store.close()


def test_dispatcher_retries_then_dead_letters_without_losing_local_event(tmp_path):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    event = make_event()
    store.append_pii_alert(event)
    sink = RecordingSink(failures=2)
    dispatcher = PiiAuditOutboxForwarder(store, sink, max_attempts=2)

    first = dispatcher.dispatch_once()
    assert first["retried"] == 1
    store._connection.execute(
        "UPDATE pii_audit_outbox SET next_attempt_at = ? WHERE event_id = ?",
        ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(), event.event_id),
    )
    second = dispatcher.dispatch_once()

    assert second["dead_lettered"] == 1
    assert store.pii_audit_delivery_stats()["dead_lettered"] == 1
    with pytest.raises(KeyError, match="not found or was already delivered"):
        store.mark_pii_audit_delivered(event.event_id)
    assert (
        store._connection.execute(
            "SELECT delivered_at, dead_lettered_at FROM pii_audit_outbox WHERE event_id = ?",
            (event.event_id,),
        ).fetchone()[0]
        is None
    )
    assert (
        store._connection.execute(
            "SELECT COUNT(*) FROM pii_security_audit_events"
        ).fetchone()[0]
        == 1
    )
    assert (
        store._connection.execute(
            "SELECT last_error_type FROM pii_audit_outbox WHERE event_id = ?",
            (event.event_id,),
        ).fetchone()[0]
        == "RuntimeError"
    )
    dispatcher.stop()
    store.close()


def test_two_store_instances_cannot_claim_the_same_event_concurrently(tmp_path):
    path = tmp_path / "audit" / "events.sqlite3"
    first_store = SQLiteUploadAuditStore(path)
    second_store = SQLiteUploadAuditStore(path)
    first_store.append_pii_alert(make_event())

    def claim(store):
        return store.claim_pii_audit_batch(limit=1, lease_seconds=120)

    with ThreadPoolExecutor(max_workers=2) as executor:
        batches = list(executor.map(claim, [first_store, second_store]))

    claimed_ids = [event.event_id for batch in batches for event in batch]
    assert len(claimed_ids) == 1
    assert len(set(claimed_ids)) == 1
    assert first_store.pii_audit_delivery_stats()["leased"] == 1
    first_store.close()
    second_store.close()


def test_http_sink_sends_bearer_token_and_idempotency_key_without_source_content():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers.get("authorization")
        captured["idempotency_key"] = request.headers.get("idempotency-key")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(202)

    sink = HttpPiiAuditSink(
        "https://audit.example.com/v1/events",
        "test-bearer-token",
        transport=httpx.MockTransport(handler),
    )
    event = make_event()
    sink.send(event)

    assert captured["authorization"] == "Bearer test-bearer-token"
    assert captured["idempotency_key"] == event.event_id
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["event_id"] == event.event_id
    assert payload["entity_types"] == ["EMAIL_ADDRESS", "PHONE_NUMBER"]
    assert "source_text" not in payload
    assert "matched_value" not in payload
    sink.close()


@pytest.mark.parametrize("status_code", [400, 401, 403, 409, 422])
def test_permanent_receiver_rejection_dead_letters_without_retry(
    tmp_path, status_code
):
    request_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(status_code, text="do not persist this receiver body")

    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    event = make_event()
    store.append_pii_alert(event)
    sink = HttpPiiAuditSink(
        "https://audit.example.com/v1/events",
        "test-bearer-token",
        transport=httpx.MockTransport(handler),
    )
    dispatcher = PiiAuditOutboxForwarder(store, sink, max_attempts=8)

    result = dispatcher.dispatch_once()

    assert result == {"claimed": 1, "delivered": 0, "retried": 0, "dead_lettered": 1}
    assert request_count == 1
    row = store._connection.execute(
        "SELECT attempts, last_error_type, dead_lettered_at "
        "FROM pii_audit_outbox WHERE event_id = ?",
        (event.event_id,),
    ).fetchone()
    assert row[0] == 1
    assert row[1] == PiiAuditPermanentDeliveryError.__name__
    assert row[2] is not None
    assert "do not persist this receiver body" not in str(row)
    dispatcher.stop()
    store.close()


@pytest.mark.parametrize("status_code", [408, 425, 429, 500, 502, 503])
def test_transient_receiver_status_uses_bounded_retry_policy(tmp_path, status_code):
    request_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(status_code)

    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    event = make_event()
    store.append_pii_alert(event)
    sink = HttpPiiAuditSink(
        "https://audit.example.com/v1/events",
        "test-bearer-token",
        transport=httpx.MockTransport(handler),
    )
    dispatcher = PiiAuditOutboxForwarder(store, sink, max_attempts=8)

    result = dispatcher.dispatch_once()

    assert result == {"claimed": 1, "delivered": 0, "retried": 1, "dead_lettered": 0}
    assert request_count == 1
    row = store._connection.execute(
        "SELECT attempts, last_error_type, dead_lettered_at, next_attempt_at "
        "FROM pii_audit_outbox WHERE event_id = ?",
        (event.event_id,),
    ).fetchone()
    assert row[0] == 1
    assert row[1] == "HTTPStatusError"
    assert row[2] is None
    assert row[3] > datetime.now(UTC).isoformat()
    dispatcher.stop()
    store.close()


def test_dead_letter_redrive_preserves_event_identity_and_supports_single_or_all(
    tmp_path,
):
    store = SQLiteUploadAuditStore(tmp_path / "audit" / "events.sqlite3")
    events = [make_event() for _ in range(3)]
    for event in events:
        store.append_pii_alert(event)
        claimed = store.claim_pii_audit_batch(limit=1, lease_seconds=60)
        assert [item.event_id for item in claimed] == [event.event_id]
        assert store.mark_pii_audit_delivery_failed(
            event.event_id,
            error_type=PiiAuditPermanentDeliveryError.__name__,
            max_attempts=1,
        )

    original_payloads = {
        row[0]: row[1]
        for row in store._connection.execute(
            "SELECT event_id, payload_json FROM pii_audit_outbox"
        ).fetchall()
    }

    assert store.redrive_dead_lettered_pii_audit(event_id=events[0].event_id) == 1
    first_row = store._connection.execute(
        "SELECT event_id, payload_json, attempts, next_attempt_at, locked_until, "
        "dead_lettered_at, last_error_type FROM pii_audit_outbox WHERE event_id = ?",
        (events[0].event_id,),
    ).fetchone()
    assert first_row[0] == events[0].event_id
    assert first_row[1] == original_payloads[events[0].event_id]
    assert first_row[2] == 0
    assert first_row[3] <= datetime.now(UTC).isoformat()
    assert first_row[4:] == (None, None, None)
    assert store.pii_audit_delivery_stats()["pending"] == 1
    assert store.pii_audit_delivery_stats()["dead_lettered"] == 2

    assert store.redrive_dead_lettered_pii_audit() == 2
    assert store.redrive_dead_lettered_pii_audit() == 0
    rows = store._connection.execute(
        "SELECT event_id, payload_json, attempts, dead_lettered_at, last_error_type "
        "FROM pii_audit_outbox ORDER BY event_id"
    ).fetchall()
    assert len(rows) == 3
    for event_id, payload_json, attempts, dead_lettered_at, last_error_type in rows:
        assert payload_json == original_payloads[event_id]
        assert attempts == 0
        assert dead_lettered_at is None
        assert last_error_type is None
    assert store.pii_audit_delivery_stats()["pending"] == 3
    assert store.pii_audit_delivery_stats()["dead_lettered"] == 0
    store.close()


@pytest.mark.parametrize(
    "url",
    [
        "http://audit.example.com/v1/events",
        "https://user:pass@audit.example.com/events",
        "https://audit.example.com/events?token=secret",
        "https://audit.example.com/events#fragment",
        "https://audit.example.com:99999/events",
    ],
)
def test_remote_sink_url_rejects_http_and_ambiguous_urls(url):
    with pytest.raises(ValueError):
        validate_pii_audit_sink_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://audit.example.com/v1/events",
        "http://127.0.0.1:8080/events",
        "http://localhost:8080/events",
        "http://[::1]:8080/events",
    ],
)
def test_sink_url_accepts_https_or_loopback_development(url):
    assert validate_pii_audit_sink_url(url) == url
