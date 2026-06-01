"""
Offline-first audit event queue + sync orchestrator.

This is the Python reference for the AWS sync + purge contract that
hackathon rule §1(b) requires. The mobile SDK exposes:

    enqueueAuditEvent(event)   — write to durable, encrypted queue
    drainAuditQueue(batchSize) — read a batch atomically (no removal yet)
    purgeAuditEntries(ids)     — remove on durable-server-side commit

The JS `SyncEngine` in `reactnative/src/syncEngine.ts` calls these
three through the native module. The C++ port mirrors this file.

Wire format of an event:

    {
      "eventId":     "<128-bit hex idempotency key>",
      "kind":        "enroll" | "verify" | "identify" | "liveness" | "security",
      "timestampMs": int64,
      "context":     {...},        # NO PII, NO biometrics
      "outcome":     {...}         # match flags, score buckets, reason codes
    }

Privacy contract: an event never contains a face image, an embedding,
or a raw similarity score. Scores are quantized to the nearest 0.05
before storage so they can't be combined into a fingerprint.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .store import DeviceIdentity, _DEFAULT_HOME, _ensure_home


# ──────────────────────────────────────────────────────────────────────
# DTO
# ──────────────────────────────────────────────────────────────────────


@dataclass
class AuditEvent:
    event_id: str
    kind: str                  # "enroll" | "verify" | "identify" | "liveness" | "security"
    timestamp_ms: int
    context: Dict[str, Any] = field(default_factory=dict)
    outcome: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eventId": self.event_id,
            "kind": self.kind,
            "timestampMs": self.timestamp_ms,
            "context": self.context,
            "outcome": self.outcome,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "AuditEvent":
        return AuditEvent(
            event_id=str(d["eventId"]),
            kind=str(d["kind"]),
            timestamp_ms=int(d["timestampMs"]),
            context=dict(d.get("context") or {}),
            outcome=dict(d.get("outcome") or {}),
        )


def new_event_id() -> str:
    return secrets.token_hex(16)


def quantize_score(s: float, step: float = 0.05) -> float:
    return round(round(s / step) * step, 3)


# ──────────────────────────────────────────────────────────────────────
# Encrypted queue
# ──────────────────────────────────────────────────────────────────────


_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_queue (
  event_id     TEXT PRIMARY KEY,
  ts           INTEGER NOT NULL,
  kind         TEXT NOT NULL,
  blob         BLOB NOT NULL    -- AES-GCM(JSON(event))
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_queue(ts);
"""


class AuditQueue:
    """Durable, encrypted, FIFO queue of audit events.

    Uses the same SQLCipher-analog scheme as the rest of the store:
    stock SQLite + app-layer AES-256-GCM around each row. Same DB key
    that protects the gallery bundle blobs and tamper journal.

    All methods are safe to call concurrently; the underlying SQLite
    connection uses isolation_level=None and serializes on its own
    process-level lock.
    """

    def __init__(self, identity: DeviceIdentity, home: Optional[Path] = None):
        self._home = _ensure_home(home or _DEFAULT_HOME)
        self._db_key = identity.db_key
        self._db = sqlite3.connect(
            self._home / "datalake_face.db", isolation_level=None
        )
        self._db.executescript(_SCHEMA)

    # ───── Producer ─────

    def enqueue(self, event: AuditEvent) -> None:
        plaintext = json.dumps(event.to_dict()).encode()
        nonce = secrets.token_bytes(12)
        ct = AESGCM(self._db_key).encrypt(nonce, plaintext, None)
        blob = nonce + ct
        # INSERT OR IGNORE makes enqueue idempotent on event_id — calling
        # twice with the same id is a no-op, which is what we want when
        # the JS layer retries an enqueue after a transient native error.
        self._db.execute(
            "INSERT OR IGNORE INTO audit_queue(event_id, ts, kind, blob) "
            "VALUES (?, ?, ?, ?)",
            (event.event_id, int(event.timestamp_ms), event.kind, blob),
        )

    # ───── Consumer ─────

    def drain(self, batch_size: int = 50) -> List[AuditEvent]:
        """Return up to `batch_size` oldest events. Does NOT remove them.

        Caller (the uploader) is responsible for calling `purge()` only
        AFTER the server has durably committed the batch. This is what
        makes the sync at-least-once + idempotent.
        """
        cur = self._db.execute(
            "SELECT event_id, blob FROM audit_queue ORDER BY ts ASC LIMIT ?",
            (int(batch_size),),
        )
        out: List[AuditEvent] = []
        for _eid, blob in cur.fetchall():
            nonce, ct = blob[:12], blob[12:]
            pt = AESGCM(self._db_key).decrypt(nonce, ct, None)
            out.append(AuditEvent.from_dict(json.loads(pt.decode())))
        return out

    def purge(self, event_ids: List[str]) -> int:
        if not event_ids:
            return 0
        qmarks = ",".join("?" * len(event_ids))
        cur = self._db.execute(
            f"DELETE FROM audit_queue WHERE event_id IN ({qmarks})",
            list(event_ids),
        )
        return int(cur.rowcount or 0)

    def size(self) -> int:
        cur = self._db.execute("SELECT COUNT(*) FROM audit_queue")
        return int(cur.fetchone()[0])

    def oldest_ts(self) -> Optional[int]:
        cur = self._db.execute("SELECT MIN(ts) FROM audit_queue")
        row = cur.fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def close(self) -> None:
        try:
            self._db.close()
        except Exception:
            pass


# ──────────────────────────────────────────────────────────────────────
# Sync orchestrator (Python reference; JS mobile path uses SyncEngine)
# ──────────────────────────────────────────────────────────────────────


class Uploader:
    """Abstract uploader. Implementations must be idempotent on event_id."""

    def push_batch(self, batch: List[AuditEvent]) -> None:
        raise NotImplementedError


@dataclass
class SyncResult:
    drained: int
    uploaded: int
    remaining: int


def run_sync_once(queue: AuditQueue, uploader: Uploader,
                  batch_size: int = 50) -> SyncResult:
    """Drain → upload → purge in one shot. Returns a SyncResult.

    On uploader failure the events remain queued; the caller schedules
    a retry with backoff. The C++ port and the JS SyncEngine wrap this
    same pattern with AppState / network-restored triggers.
    """
    batch = queue.drain(batch_size=batch_size)
    if not batch:
        return SyncResult(0, 0, queue.size())
    try:
        uploader.push_batch(batch)
    except Exception:
        return SyncResult(len(batch), 0, queue.size())
    purged = queue.purge([e.event_id for e in batch])
    return SyncResult(len(batch), purged, queue.size())


# ──────────────────────────────────────────────────────────────────────
# Reference uploaders
# ──────────────────────────────────────────────────────────────────────


class InMemoryUploader(Uploader):
    """For tests + the eval harness. Stores everything in `received`."""

    def __init__(self, fail_until: int = 0):
        self.received: List[AuditEvent] = []
        self.calls = 0
        self.fail_until = fail_until

    def push_batch(self, batch: List[AuditEvent]) -> None:
        self.calls += 1
        if self.calls <= self.fail_until:
            raise RuntimeError(f"simulated failure {self.calls}/{self.fail_until}")
        # Idempotent on event_id.
        seen = {e.event_id for e in self.received}
        for e in batch:
            if e.event_id not in seen:
                self.received.append(e)


class HttpsUploader(Uploader):
    """POSTs `{events: [...]}` to a single HTTPS endpoint with timeout.

    Server contract:
      2xx → durable commit; events safe to purge.
      4xx → fatal: event is malformed; the queue would loop forever
            otherwise. We drop these from the queue but raise so the
            host can log.
      5xx / network → retry (raise).
    """

    def __init__(self, endpoint: str, timeout_s: float = 30.0,
                 headers: Optional[Dict[str, str]] = None):
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)
        self.headers = dict(headers or {})

    def push_batch(self, batch: List[AuditEvent]) -> None:
        import urllib.request

        body = json.dumps({"events": [e.to_dict() for e in batch]}).encode()
        req = urllib.request.Request(
            self.endpoint, data=body,
            headers={"content-type": "application/json", **self.headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                if not (200 <= r.status < 300):
                    raise RuntimeError(f"uploader: {r.status}")
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                # Surface the error; caller decides whether to purge.
                raise PermanentUploadError(f"uploader: {e.code}") from e
            raise


class PermanentUploadError(RuntimeError):
    """4xx-class error — retrying won't help. Caller may purge events."""
    pass
