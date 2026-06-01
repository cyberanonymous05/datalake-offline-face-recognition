"""
Encrypted on-disk store: cached gallery bundles, anti-replay high-water
marks, tamper journal, and the SDK's device keypair.

Production: SQLCipher (page-level AES-256). Reference: stock SQLite with
app-layer AES-256-GCM around each blob. Same logical schema.

The DB master key is generated on first init and stored under
$DATALAKE_FACE_HOME/keystore.json. On a real device it lives in the
hardware Keystore / Keychain.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from nacl.public import PrivateKey
from nacl.signing import SigningKey

from .types import ReasonCode, SecurityEvent

_DEFAULT_HOME = Path(os.environ.get("DATALAKE_FACE_HOME", str(Path.home() / ".datalake_face")))


# ──────────────────────────────────────────────────────────────────────
# Keystore (hardware-backed analog)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class DeviceIdentity:
    device_id: bytes              # 32 bytes
    x25519_privkey: PrivateKey
    db_key: bytes                 # 32 bytes


def _ensure_home(home: Path) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    return home


def load_or_create_identity(home: Optional[Path] = None) -> DeviceIdentity:
    home = _ensure_home(home or _DEFAULT_HOME)
    ks = home / "keystore.json"
    if ks.exists():
        d = json.loads(ks.read_text())
        return DeviceIdentity(
            device_id=bytes.fromhex(d["device_id"]),
            x25519_privkey=PrivateKey(bytes.fromhex(d["x25519_priv"])),
            db_key=bytes.fromhex(d["db_key"]),
        )
    ident = DeviceIdentity(
        device_id=secrets.token_bytes(32),
        x25519_privkey=PrivateKey.generate(),
        db_key=secrets.token_bytes(32),
    )
    ks.write_text(
        json.dumps(
            {
                "device_id": ident.device_id.hex(),
                "x25519_priv": ident.x25519_privkey.encode().hex(),
                "db_key": ident.db_key.hex(),
            }
        )
    )
    os.chmod(ks, 0o600)
    return ident


# ──────────────────────────────────────────────────────────────────────
# Encrypted blob helpers
# ──────────────────────────────────────────────────────────────────────


def _enc(key: bytes, plaintext: bytes) -> bytes:
    nonce = secrets.token_bytes(12)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, None)


def _dec(key: bytes, blob: bytes) -> bytes:
    return AESGCM(key).decrypt(blob[:12], blob[12:], None)


# ──────────────────────────────────────────────────────────────────────
# Store
# ──────────────────────────────────────────────────────────────────────


_SCHEMA = """
CREATE TABLE IF NOT EXISTS bundles (
  bundle_id    BLOB PRIMARY KEY,
  site_id      TEXT NOT NULL,
  issued_at    INTEGER NOT NULL,
  expires_at   INTEGER NOT NULL,
  grace        INTEGER NOT NULL,
  blob         BLOB NOT NULL          -- AES-GCM(serialized raw bundle)
);
CREATE INDEX IF NOT EXISTS idx_bundles_site ON bundles(site_id);

CREATE TABLE IF NOT EXISTS replay_hwm (
  site_id          TEXT PRIMARY KEY,
  highest_issued_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS tamper_journal (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp_ms INTEGER NOT NULL,
  blob         BLOB NOT NULL          -- AES-GCM(json(code, detail))
);

CREATE TABLE IF NOT EXISTS revocations (
  subject_id TEXT PRIMARY KEY,
  revoked_at INTEGER NOT NULL
);
"""

TAMPER_JOURNAL_CAP = 1000


class EncryptedStore:
    def __init__(self, identity: DeviceIdentity, home: Optional[Path] = None):
        self.home = _ensure_home(home or _DEFAULT_HOME)
        self.identity = identity
        self.db_path = self.home / "datalake_face.db"
        self._conn = sqlite3.connect(self.db_path, isolation_level=None)
        self._conn.executescript(_SCHEMA)

    # ───── Bundles ─────

    def store_bundle(
        self,
        bundle_id: bytes,
        site_id: str,
        issued_at: int,
        expires_at: int,
        grace: bool,
        raw_bundle: bytes,
    ) -> None:
        blob = _enc(self.identity.db_key, raw_bundle)
        self._conn.execute(
            "INSERT OR REPLACE INTO bundles "
            "(bundle_id, site_id, issued_at, expires_at, grace, blob) "
            "VALUES (?,?,?,?,?,?)",
            (bundle_id, site_id, int(issued_at), int(expires_at), int(grace), blob),
        )

    def load_bundle(self, site_id: str) -> Optional[bytes]:
        cur = self._conn.execute(
            "SELECT blob FROM bundles WHERE site_id = ? "
            "ORDER BY issued_at DESC LIMIT 1",
            (site_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return _dec(self.identity.db_key, row[0])

    def purge_bundles(self, site_id: Optional[str] = None) -> int:
        if site_id is None:
            cur = self._conn.execute("DELETE FROM bundles")
        else:
            cur = self._conn.execute("DELETE FROM bundles WHERE site_id = ?", (site_id,))
        return int(cur.rowcount or 0)

    # ───── Replay HWM ─────

    def get_replay_hwm(self, site_id: str) -> Optional[int]:
        cur = self._conn.execute(
            "SELECT highest_issued_at FROM replay_hwm WHERE site_id = ?", (site_id,)
        )
        row = cur.fetchone()
        return int(row[0]) if row else None

    def bump_replay_hwm(self, site_id: str, issued_at: int) -> None:
        self._conn.execute(
            "INSERT INTO replay_hwm(site_id, highest_issued_at) VALUES(?,?) "
            "ON CONFLICT(site_id) DO UPDATE SET highest_issued_at = "
            "MAX(highest_issued_at, excluded.highest_issued_at)",
            (site_id, int(issued_at)),
        )

    # ───── Tamper journal ─────

    def append_security_event(self, code: ReasonCode, detail: str) -> None:
        ts = int(time.time() * 1000)
        blob = _enc(
            self.identity.db_key,
            json.dumps({"code": code.value, "detail": detail}).encode(),
        )
        self._conn.execute(
            "INSERT INTO tamper_journal(timestamp_ms, blob) VALUES(?,?)", (ts, blob)
        )
        # FIFO cap.
        self._conn.execute(
            "DELETE FROM tamper_journal WHERE id IN ("
            "  SELECT id FROM tamper_journal ORDER BY id ASC LIMIT MAX(0, ("
            "    SELECT COUNT(*) FROM tamper_journal) - ?))",
            (TAMPER_JOURNAL_CAP,),
        )

    def read_security_journal(self, consume: bool = False) -> List[SecurityEvent]:
        cur = self._conn.execute(
            "SELECT id, timestamp_ms, blob FROM tamper_journal ORDER BY id ASC"
        )
        out: List[SecurityEvent] = []
        ids: List[int] = []
        for _id, ts, blob in cur.fetchall():
            ids.append(_id)
            payload = json.loads(_dec(self.identity.db_key, blob).decode())
            out.append(
                SecurityEvent(
                    timestamp_ms=int(ts),
                    code=ReasonCode(payload["code"]),
                    detail=str(payload["detail"]),
                )
            )
        if consume and ids:
            qmarks = ",".join("?" * len(ids))
            self._conn.execute(
                f"DELETE FROM tamper_journal WHERE id IN ({qmarks})", ids
            )
        return out

    # ───── Revocations (local overlay for purge()) ─────

    def revoke_subject(self, subject_id: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO revocations(subject_id, revoked_at) VALUES(?,?)",
            (subject_id, int(time.time())),
        )

    def is_revoked(self, subject_id: str) -> bool:
        cur = self._conn.execute(
            "SELECT 1 FROM revocations WHERE subject_id = ?", (subject_id,)
        )
        return cur.fetchone() is not None

    # ───── Inventory ─────

    def inventory(self) -> dict:
        b_count = self._conn.execute("SELECT COUNT(*) FROM bundles").fetchone()[0]
        oldest = self._conn.execute(
            "SELECT MIN(issued_at) FROM bundles"
        ).fetchone()[0]
        t_count = self._conn.execute(
            "SELECT COUNT(*) FROM tamper_journal"
        ).fetchone()[0]
        size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "cached_bundles": int(b_count),
            "tamper_journal_events": int(t_count),
            "oldest_bundle_issued_at": int(oldest) if oldest is not None else None,
            "storage_bytes": int(size),
        }

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
