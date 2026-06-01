import tempfile
from pathlib import Path

from datalake_face.store import EncryptedStore, load_or_create_identity
from datalake_face.types import ReasonCode


def test_identity_persists():
    with tempfile.TemporaryDirectory() as d:
        i1 = load_or_create_identity(Path(d))
        i2 = load_or_create_identity(Path(d))
        assert i1.device_id == i2.device_id
        assert i1.x25519_privkey.encode() == i2.x25519_privkey.encode()
        assert i1.db_key == i2.db_key


def test_replay_hwm_monotonic():
    with tempfile.TemporaryDirectory() as d:
        ident = load_or_create_identity(Path(d))
        s = EncryptedStore(ident, home=Path(d))
        assert s.get_replay_hwm("SITE-A") is None
        s.bump_replay_hwm("SITE-A", 100)
        s.bump_replay_hwm("SITE-A", 50)  # older — must NOT lower
        assert s.get_replay_hwm("SITE-A") == 100
        s.bump_replay_hwm("SITE-A", 200)
        assert s.get_replay_hwm("SITE-A") == 200


def test_bundle_round_trip_blob():
    with tempfile.TemporaryDirectory() as d:
        ident = load_or_create_identity(Path(d))
        s = EncryptedStore(ident, home=Path(d))
        raw = b"\x00\x01\x02" * 100
        s.store_bundle(b"bid".ljust(16, b"\0"), "SITE-A", 123, 456, False, raw)
        out = s.load_bundle("SITE-A")
        assert out == raw


def test_tamper_journal_appends_and_caps():
    with tempfile.TemporaryDirectory() as d:
        ident = load_or_create_identity(Path(d))
        s = EncryptedStore(ident, home=Path(d))
        for i in range(1005):
            s.append_security_event(ReasonCode.BUNDLE_REPLAY, f"e{i}")
        events = s.read_security_journal()
        assert len(events) == 1000
        assert events[-1].detail == "e1004"


def test_journal_consume():
    with tempfile.TemporaryDirectory() as d:
        ident = load_or_create_identity(Path(d))
        s = EncryptedStore(ident, home=Path(d))
        s.append_security_event(ReasonCode.BUNDLE_SIGNATURE_INVALID, "x")
        a = s.read_security_journal(consume=True)
        b = s.read_security_journal()
        assert len(a) == 1
        assert len(b) == 0
