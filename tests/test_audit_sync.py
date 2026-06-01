"""Tests for the offline audit queue + sync orchestrator."""

import tempfile
import time
from pathlib import Path

import pytest

from datalake_face.audit import (
    AuditEvent,
    AuditQueue,
    InMemoryUploader,
    new_event_id,
    quantize_score,
    run_sync_once,
)
from datalake_face.store import load_or_create_identity


def _make_queue(tmp_path: Path) -> AuditQueue:
    ident = load_or_create_identity(tmp_path)
    return AuditQueue(ident, home=tmp_path)


def _make_event(kind="identify", outcome=None) -> AuditEvent:
    return AuditEvent(
        event_id=new_event_id(),
        kind=kind,
        timestamp_ms=int(time.time() * 1000),
        context={"siteId": "SITE-A"},
        outcome=outcome or {"match": True},
    )


def test_enqueue_and_size():
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        assert q.size() == 0
        q.enqueue(_make_event())
        q.enqueue(_make_event())
        assert q.size() == 2


def test_drain_returns_oldest_first():
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        e1 = AuditEvent(new_event_id(), "verify", 1000, {}, {})
        e2 = AuditEvent(new_event_id(), "verify", 2000, {}, {})
        q.enqueue(e2)
        q.enqueue(e1)
        batch = q.drain(batch_size=10)
        # e1 timestamp is older → comes first.
        assert [e.event_id for e in batch] == [e1.event_id, e2.event_id]


def test_drain_does_not_remove():
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        q.enqueue(_make_event())
        q.drain(batch_size=10)
        assert q.size() == 1


def test_purge_removes_only_given_ids():
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        e1, e2 = _make_event(), _make_event()
        q.enqueue(e1); q.enqueue(e2)
        n = q.purge([e1.event_id])
        assert n == 1
        assert q.size() == 1
        # Calling purge with the already-removed id is a no-op (idempotent).
        n2 = q.purge([e1.event_id])
        assert n2 == 0


def test_enqueue_is_idempotent_on_event_id():
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        e = _make_event()
        q.enqueue(e)
        q.enqueue(e)
        q.enqueue(e)
        assert q.size() == 1


def test_encryption_round_trip_preserves_event_fields():
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        e = AuditEvent(
            new_event_id(), "identify", 123456789,
            context={"siteId": "SITE-A", "policy": "standard"},
            outcome={"match": True, "score_q": 0.55, "reasons": ["OK"]},
        )
        q.enqueue(e)
        [got] = q.drain()
        assert got.event_id == e.event_id
        assert got.kind == "identify"
        assert got.timestamp_ms == 123456789
        assert got.context == e.context
        assert got.outcome == e.outcome


def test_run_sync_once_drains_uploads_purges():
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        for _ in range(5):
            q.enqueue(_make_event())
        up = InMemoryUploader()
        r = run_sync_once(q, up)
        assert r.drained == 5
        assert r.uploaded == 5
        assert r.remaining == 0
        assert q.size() == 0
        assert len(up.received) == 5


def test_run_sync_once_failure_leaves_events_queued():
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        for _ in range(3):
            q.enqueue(_make_event())
        up = InMemoryUploader(fail_until=2)
        # Two failures: events remain.
        r1 = run_sync_once(q, up)
        assert r1.uploaded == 0
        assert q.size() == 3
        r2 = run_sync_once(q, up)
        assert r2.uploaded == 0
        assert q.size() == 3
        # Third call succeeds.
        r3 = run_sync_once(q, up)
        assert r3.uploaded == 3
        assert q.size() == 0


def test_run_sync_once_idempotent_under_partial_retry():
    """If the uploader 'half-commits' and we retry, the server-side
    idempotency on event_id means no duplicates land on the server."""
    with tempfile.TemporaryDirectory() as d:
        q = _make_queue(Path(d))
        events = [_make_event() for _ in range(4)]
        for e in events:
            q.enqueue(e)
        up = InMemoryUploader()
        # First sync commits all 4 — but pretend purge "didn't happen"
        # by re-enqueueing the same events (simulating a crash between
        # uploader success and purge).
        run_sync_once(q, up)
        for e in events:
            q.enqueue(e)   # idempotent on event_id, so no extras
        run_sync_once(q, up)
        # Server should still have exactly 4 — no duplicates.
        assert len(up.received) == 4


def test_quantize_score_buckets():
    # Documented behavior: round to nearest 0.05, half-even (banker's).
    # 0.475 / 0.05 = 9.5 but 0.475 isn't exactly representable in float,
    # so the actual quotient is 9.4999... → 9 → 0.45. The contract that
    # matters for the audit log is "scores collapse into 21 buckets, no
    # finer-grained signal leaks" — exact tie semantics are unimportant.
    assert quantize_score(0.523) == 0.5
    assert quantize_score(0.527) == 0.55
    assert quantize_score(0.0) == 0.0
    assert quantize_score(1.0) == 1.0
    # Coverage: every output is on a 0.05 grid.
    for x in [0.0, 0.123, 0.456, 0.789, 0.999, 1.0]:
        q = quantize_score(x)
        assert abs(q / 0.05 - round(q / 0.05)) < 1e-6, (x, q)
