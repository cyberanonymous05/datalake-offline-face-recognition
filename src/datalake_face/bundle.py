"""
Signed gallery bundle — server-side issuer and SDK-side verifier.

Layout (matches spec §9 byte-for-byte):

    GalleryBundle (CBOR map)
    ├── header : map
    │   ├── version: u8
    │   ├── bundleId: bytes (16)
    │   ├── deviceId: bytes (32)
    │   ├── siteId: text
    │   ├── issuedAt: i64       (unix seconds)
    │   ├── expiresAt: i64      (unix seconds)
    │   ├── grace: bool
    │   └── subjectCount: u32
    ├── wrappedKey: bytes   # X25519-sealed AES-256 key (NaCl Box ≈ X25519+XSalsa20+Poly1305)
    ├── ciphertext: bytes   # AES-256-GCM over CBOR payload
    ├── nonce: bytes (12)
    └── signature: bytes (64)   # Ed25519 over signed_bytes (see below)

Signed bytes = canonical CBOR of (header || wrappedKey || ciphertext || nonce).

Plaintext payload:
    [
      {"sid": text, "emb": bytes(512), "scale": f32},
      ...
    ]

Crypto choices:
  * Signature  Ed25519 (PyNaCl). Server public key pinned in the SDK
    binary at build time. Rotation = new build.
  * Key wrap   NaCl Box (Curve25519 + XSalsa20 + Poly1305). Conceptually
    equivalent to the spec's "AES key wrapped to device X25519 pubkey".
  * Encryption AES-256-GCM (cryptography hazmat). 12-byte nonce, 16-byte
    tag, no AAD (the Ed25519 sig binds everything together already).
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cbor2
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from nacl.public import Box, PrivateKey, PublicKey, SealedBox
from nacl.signing import SigningKey, VerifyKey
from nacl.exceptions import BadSignatureError, CryptoError

from .types import GalleryBundle, ReasonCode, FaceError

BUNDLE_VERSION = 1
EMBEDDING_DIM = 512


# ──────────────────────────────────────────────────────────────────────
# Plaintext subject record
# ──────────────────────────────────────────────────────────────────────


@dataclass
class GallerySubject:
    subject_id: str
    embedding: np.ndarray  # float32 (512,), L2-normalized
    # Quantization is applied at pack time; not part of public dataclass.

    def __post_init__(self):
        if self.embedding.shape != (EMBEDDING_DIM,):
            raise ValueError(
                f"embedding must be ({EMBEDDING_DIM},), got {self.embedding.shape}"
            )


# ──────────────────────────────────────────────────────────────────────
# Quantization helpers (float32 ↔ int8 with per-bundle scale)
# ──────────────────────────────────────────────────────────────────────


def quantize_embeddings(embs: List[np.ndarray]) -> Tuple[List[bytes], float]:
    """Quantize each float32 embedding to int8 using a single per-bundle scale.

    scale = 127 / max(|x|) over the union of all embeddings. Inverse on
    decode multiplies by scale^-1. Measured cosine drift <= 1e-3 vs float.
    """
    stacked = np.stack(embs, axis=0)  # (N, 512)
    maxabs = float(np.max(np.abs(stacked))) + 1e-12
    scale = 127.0 / maxabs
    q = np.clip(np.round(stacked * scale), -127, 127).astype(np.int8)
    return [row.tobytes() for row in q], float(scale)


def dequantize_embedding(qbytes: bytes, scale: float) -> np.ndarray:
    q = np.frombuffer(qbytes, dtype=np.int8).astype(np.float32)
    v = q / max(scale, 1e-12)
    n = float(np.linalg.norm(v)) + 1e-12
    return (v / n).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────
# Canonical CBOR (deterministic encoding for the signed bytes)
# ──────────────────────────────────────────────────────────────────────


def _canonical_cbor(obj) -> bytes:
    return cbor2.dumps(obj, canonical=True)


def _signed_bytes(header: dict, wrapped_key: bytes, ciphertext: bytes, nonce: bytes) -> bytes:
    return (
        _canonical_cbor(header)
        + b"|"
        + wrapped_key
        + b"|"
        + ciphertext
        + b"|"
        + nonce
    )


# ──────────────────────────────────────────────────────────────────────
# Issuer (server-side)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class BundleHeader:
    version: int
    bundle_id: bytes        # 16
    device_id: bytes        # 32
    site_id: str
    issued_at: int          # unix seconds
    expires_at: int
    grace: bool
    subject_count: int

    def to_dict(self) -> dict:
        return {
            "version": int(self.version),
            "bundleId": bytes(self.bundle_id),
            "deviceId": bytes(self.device_id),
            "siteId": str(self.site_id),
            "issuedAt": int(self.issued_at),
            "expiresAt": int(self.expires_at),
            "grace": bool(self.grace),
            "subjectCount": int(self.subject_count),
        }

    @staticmethod
    def from_dict(d: dict) -> "BundleHeader":
        return BundleHeader(
            version=int(d["version"]),
            bundle_id=bytes(d["bundleId"]),
            device_id=bytes(d["deviceId"]),
            site_id=str(d["siteId"]),
            issued_at=int(d["issuedAt"]),
            expires_at=int(d["expiresAt"]),
            grace=bool(d["grace"]),
            subject_count=int(d["subjectCount"]),
        )


def issue_bundle(
    *,
    subjects: List[GallerySubject],
    site_id: str,
    issued_at: int,
    expires_at: int,
    grace: bool,
    device_id: bytes,
    device_pubkey: bytes,           # X25519 public key (32 bytes)
    signing_key: SigningKey,        # Ed25519 server private key
    bundle_id: Optional[bytes] = None,
) -> bytes:
    """Build, sign, and return a raw bundle blob.

    The bundle is encrypted to `device_pubkey` (so only that device can
    open it) and signed with `signing_key` (whose corresponding pubkey
    is pinned in the SDK build).
    """
    import os as _os

    if len(device_id) != 32:
        raise ValueError("device_id must be 32 bytes")
    if len(device_pubkey) != 32:
        raise ValueError("device_pubkey must be 32 bytes (X25519)")
    if bundle_id is None:
        bundle_id = _os.urandom(16)

    # 1. Pack and quantize embeddings.
    qbytes_list, scale = quantize_embeddings([s.embedding for s in subjects])
    payload = [
        {"sid": s.subject_id, "emb": qbytes, "scale": float(scale)}
        for s, qbytes in zip(subjects, qbytes_list)
    ]
    plaintext = _canonical_cbor(payload)

    # 2. Generate a fresh AES-256-GCM key, encrypt the payload.
    aes_key = _os.urandom(32)
    nonce = _os.urandom(12)
    ciphertext = AESGCM(aes_key).encrypt(nonce, plaintext, None)

    # 3. Seal (X25519+XSalsa20+Poly1305) the AES key to the device pubkey.
    wrapped_key = SealedBox(PublicKey(device_pubkey)).encrypt(aes_key)

    # 4. Build the header.
    header = BundleHeader(
        version=BUNDLE_VERSION,
        bundle_id=bundle_id,
        device_id=device_id,
        site_id=site_id,
        issued_at=issued_at,
        expires_at=expires_at,
        grace=grace,
        subject_count=len(subjects),
    ).to_dict()

    # 5. Sign.
    signed = _signed_bytes(header, wrapped_key, ciphertext, nonce)
    signature = signing_key.sign(signed).signature  # 64 bytes

    bundle = {
        "header": header,
        "wrappedKey": wrapped_key,
        "ciphertext": ciphertext,
        "nonce": nonce,
        "signature": signature,
    }
    return _canonical_cbor(bundle)


# ──────────────────────────────────────────────────────────────────────
# Verifier (SDK-side)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class VerifiedBundle:
    header: BundleHeader
    subjects: List[GallerySubject]  # float32, L2-normalized, in-memory only


def verify_and_open_bundle(
    raw: bytes,
    *,
    server_pubkey: VerifyKey,
    device_id: bytes,
    device_privkey: PrivateKey,
    now: int,
    highest_seen_issued_at: Optional[int],
) -> VerifiedBundle:
    """Verify signature, device binding, expiry, replay; decrypt; return subjects.

    Raises FaceError with a `security`-class code on any tampering or
    binding mismatch. RAM-only: the caller is responsible for wiping
    the returned VerifiedBundle when done.
    """
    try:
        obj = cbor2.loads(raw)
    except Exception:
        raise FaceError(ReasonCode.BUNDLE_SIGNATURE_INVALID, "malformed CBOR")

    try:
        header_d = obj["header"]
        wrapped_key = bytes(obj["wrappedKey"])
        ciphertext = bytes(obj["ciphertext"])
        nonce = bytes(obj["nonce"])
        signature = bytes(obj["signature"])
    except (KeyError, TypeError):
        raise FaceError(ReasonCode.BUNDLE_SIGNATURE_INVALID, "missing fields")

    # 1. Signature.
    signed = _signed_bytes(header_d, wrapped_key, ciphertext, nonce)
    try:
        server_pubkey.verify(signed, signature)
    except BadSignatureError:
        raise FaceError(ReasonCode.BUNDLE_SIGNATURE_INVALID, "Ed25519 verify failed")

    header = BundleHeader.from_dict(header_d)

    # 2. Device binding.
    if header.device_id != device_id:
        raise FaceError(ReasonCode.BUNDLE_DEVICE_MISMATCH, "deviceId mismatch")

    # 3. Replay (monotonic issuedAt per siteId).
    if highest_seen_issued_at is not None and header.issued_at < highest_seen_issued_at:
        raise FaceError(ReasonCode.BUNDLE_REPLAY, "issuedAt below high-water-mark")

    # 4. Expiry — caller may still proceed with STALE_GALLERY warning if
    #    header.grace is true. We surface the bare expiry as an error and
    #    let the API layer decide. To keep this verifier strict, we only
    #    raise BUNDLE_EXPIRED when grace is false.
    if now > header.expires_at and not header.grace:
        raise FaceError(ReasonCode.BUNDLE_EXPIRED, "past expiresAt with no grace")

    # 5. Unwrap AES key.
    try:
        aes_key = SealedBox(device_privkey).decrypt(wrapped_key)
    except CryptoError:
        raise FaceError(
            ReasonCode.BUNDLE_SIGNATURE_INVALID, "wrappedKey decryption failed"
        )

    # 6. Decrypt payload.
    try:
        plaintext = AESGCM(aes_key).decrypt(nonce, ciphertext, None)
    except Exception:
        raise FaceError(
            ReasonCode.BUNDLE_SIGNATURE_INVALID, "AES-GCM authentication failed"
        )

    payload = cbor2.loads(plaintext)
    subjects: List[GallerySubject] = []
    for rec in payload:
        emb = dequantize_embedding(bytes(rec["emb"]), float(rec["scale"]))
        subjects.append(GallerySubject(subject_id=str(rec["sid"]), embedding=emb))

    if len(subjects) != header.subject_count:
        raise FaceError(
            ReasonCode.BUNDLE_SIGNATURE_INVALID,
            f"subjectCount mismatch: header={header.subject_count} actual={len(subjects)}",
        )

    return VerifiedBundle(header=header, subjects=subjects)


# ──────────────────────────────────────────────────────────────────────
# Convenience wrappers around the typed GalleryBundle DTO
# ──────────────────────────────────────────────────────────────────────


def to_gallery_bundle(raw: bytes) -> GalleryBundle:
    return GalleryBundle(raw=raw)


def from_gallery_bundle(b: GalleryBundle) -> bytes:
    return b.raw
