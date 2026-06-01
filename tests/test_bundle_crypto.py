"""Crypto contract tests for the gallery bundle layer."""

import time

import numpy as np
import pytest
from nacl.public import PrivateKey
from nacl.signing import SigningKey

from datalake_face.bundle import (
    BUNDLE_VERSION,
    GallerySubject,
    issue_bundle,
    verify_and_open_bundle,
    quantize_embeddings,
    dequantize_embedding,
)
from datalake_face.types import FaceError, ReasonCode


def _rand_embedding(seed: int) -> np.ndarray:
    rs = np.random.RandomState(seed)
    v = rs.randn(512).astype(np.float32)
    return v / np.linalg.norm(v)


def _fixtures(n_subjects=3):
    server = SigningKey.generate()
    device_priv = PrivateKey.generate()
    device_pub = device_priv.public_key.encode()
    device_id = b"\x11" * 32
    subjects = [
        GallerySubject(subject_id=f"sid-{i}", embedding=_rand_embedding(i))
        for i in range(n_subjects)
    ]
    return server, device_priv, device_pub, device_id, subjects


def test_round_trip_succeeds():
    server, dpriv, dpub, did, subjects = _fixtures()
    now = int(time.time())
    raw = issue_bundle(
        subjects=subjects,
        site_id="SITE-A",
        issued_at=now,
        expires_at=now + 86400,
        grace=False,
        device_id=did,
        device_pubkey=dpub,
        signing_key=server,
    )
    opened = verify_and_open_bundle(
        raw,
        server_pubkey=server.verify_key,
        device_id=did,
        device_privkey=dpriv,
        now=now + 60,
        highest_seen_issued_at=None,
    )
    assert opened.header.version == BUNDLE_VERSION
    assert opened.header.site_id == "SITE-A"
    assert len(opened.subjects) == len(subjects)
    # Quantization should round-trip with cosine drift ≤ 1e-3.
    for orig, got in zip(subjects, opened.subjects):
        cos = float(np.dot(orig.embedding, got.embedding))
        assert cos > 0.999, cos


def test_signature_tamper_detected():
    server, dpriv, dpub, did, subjects = _fixtures()
    now = int(time.time())
    raw = issue_bundle(
        subjects=subjects, site_id="SITE-A", issued_at=now, expires_at=now + 86400,
        grace=False, device_id=did, device_pubkey=dpub, signing_key=server,
    )
    # Flip a byte deep in the middle.
    tampered = bytearray(raw)
    tampered[len(tampered) // 2] ^= 0x55
    with pytest.raises(FaceError) as ei:
        verify_and_open_bundle(
            bytes(tampered),
            server_pubkey=server.verify_key,
            device_id=did, device_privkey=dpriv,
            now=now + 1, highest_seen_issued_at=None,
        )
    assert ei.value.code == ReasonCode.BUNDLE_SIGNATURE_INVALID


def test_device_id_mismatch():
    server, dpriv, dpub, did, subjects = _fixtures()
    now = int(time.time())
    raw = issue_bundle(
        subjects=subjects, site_id="SITE-A", issued_at=now, expires_at=now + 86400,
        grace=False, device_id=did, device_pubkey=dpub, signing_key=server,
    )
    other_did = b"\x22" * 32
    with pytest.raises(FaceError) as ei:
        verify_and_open_bundle(
            raw, server_pubkey=server.verify_key,
            device_id=other_did, device_privkey=dpriv,
            now=now + 1, highest_seen_issued_at=None,
        )
    assert ei.value.code == ReasonCode.BUNDLE_DEVICE_MISMATCH


def test_wrong_device_privkey_fails_unwrap():
    server, _dpriv, dpub, did, subjects = _fixtures()
    other_priv = PrivateKey.generate()
    now = int(time.time())
    raw = issue_bundle(
        subjects=subjects, site_id="SITE-A", issued_at=now, expires_at=now + 86400,
        grace=False, device_id=did, device_pubkey=dpub, signing_key=server,
    )
    with pytest.raises(FaceError) as ei:
        verify_and_open_bundle(
            raw, server_pubkey=server.verify_key,
            device_id=did, device_privkey=other_priv,
            now=now + 1, highest_seen_issued_at=None,
        )
    assert ei.value.code == ReasonCode.BUNDLE_SIGNATURE_INVALID


def test_replay_detected():
    server, dpriv, dpub, did, subjects = _fixtures()
    now = int(time.time())
    raw = issue_bundle(
        subjects=subjects, site_id="SITE-A", issued_at=now - 100, expires_at=now + 86400,
        grace=False, device_id=did, device_pubkey=dpub, signing_key=server,
    )
    with pytest.raises(FaceError) as ei:
        verify_and_open_bundle(
            raw, server_pubkey=server.verify_key,
            device_id=did, device_privkey=dpriv,
            now=now, highest_seen_issued_at=now - 50,
        )
    assert ei.value.code == ReasonCode.BUNDLE_REPLAY


def test_expired_no_grace():
    server, dpriv, dpub, did, subjects = _fixtures()
    now = int(time.time())
    raw = issue_bundle(
        subjects=subjects, site_id="SITE-A",
        issued_at=now - 1000, expires_at=now - 100,
        grace=False, device_id=did, device_pubkey=dpub, signing_key=server,
    )
    with pytest.raises(FaceError) as ei:
        verify_and_open_bundle(
            raw, server_pubkey=server.verify_key,
            device_id=did, device_privkey=dpriv,
            now=now, highest_seen_issued_at=None,
        )
    assert ei.value.code == ReasonCode.BUNDLE_EXPIRED


def test_expired_with_grace_passes():
    server, dpriv, dpub, did, subjects = _fixtures()
    now = int(time.time())
    raw = issue_bundle(
        subjects=subjects, site_id="SITE-A",
        issued_at=now - 1000, expires_at=now - 100,
        grace=True, device_id=did, device_pubkey=dpub, signing_key=server,
    )
    opened = verify_and_open_bundle(
        raw, server_pubkey=server.verify_key,
        device_id=did, device_privkey=dpriv,
        now=now, highest_seen_issued_at=None,
    )
    assert opened.header.grace is True


def test_quantization_round_trip_accuracy():
    embs = [_rand_embedding(i) for i in range(50)]
    qs, scale = quantize_embeddings(embs)
    cos_min = 1.0
    for orig, q in zip(embs, qs):
        decoded = dequantize_embedding(q, scale)
        cos_min = min(cos_min, float(np.dot(orig, decoded)))
    assert cos_min > 0.999, cos_min
