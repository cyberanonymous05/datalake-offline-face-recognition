"""
datalake-face CLI — exercises the SDK from disk.

Commands:
  init           create a device identity + emit device pubkey
  server-keygen  emit an Ed25519 signing keypair for the server
  enroll         enroll a person from one or more image files → Template JSON
  issue-bundle   build a signed gallery bundle from a directory of templates
  verify         1:1 verify an image against a template JSON
  identify       1:N identify an image against a bundle
  liveness       passive liveness on a single image
  inventory      print on-device data inventory
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
from nacl.signing import SigningKey, VerifyKey

from .api import DatalakeFace
from .bundle import GallerySubject, issue_bundle
from .types import (
    FaceFrame,
    GalleryBundle,
    IdentifyPolicy,
    LivenessMode,
    VerifyPolicy,
)


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────


def _load_image(p: str) -> np.ndarray:
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read image: {p}")
    return img


def _frames_from_paths(paths: List[str]) -> List[FaceFrame]:
    return [FaceFrame(pixels=_load_image(p), timestamp_ms=int(time.time() * 1000) + i)
            for i, p in enumerate(paths)]


def _make_sdk(args) -> DatalakeFace:
    server_pub = base64.b64decode(_read_text(args.server_pubkey))
    return DatalakeFace(
        server_pubkey=server_pub,
        model_dir=args.model_dir,
        home=args.home,
    )


def _read_text(p: str) -> str:
    return Path(p).read_text().strip()


def _save_template_json(tmpl, path: str) -> None:
    Path(path).write_text(
        json.dumps(
            {
                "embedding_b64": base64.b64encode(tmpl.embedding.astype(np.float32).tobytes()).decode(),
                "quality_score": tmpl.quality_score,
                "sdk_version": tmpl.sdk_version,
                "model_version": tmpl.model_version,
                "capture_meta": tmpl.capture_meta,
            },
            indent=2,
        )
    )


def _load_template_json(path: str):
    from .types import Template
    d = json.loads(Path(path).read_text())
    emb = np.frombuffer(base64.b64decode(d["embedding_b64"]), dtype=np.float32).copy()
    return Template(
        embedding=emb,
        quality_score=float(d["quality_score"]),
        sdk_version=str(d["sdk_version"]),
        model_version=int(d["model_version"]),
        capture_meta=dict(d.get("capture_meta", {})),
    )


# ─────────────────────────────────────────────────────────────────────
# Commands
# ─────────────────────────────────────────────────────────────────────


def cmd_server_keygen(args):
    sk = SigningKey.generate()
    Path(args.priv).write_text(base64.b64encode(sk.encode()).decode())
    Path(args.pub).write_text(base64.b64encode(sk.verify_key.encode()).decode())
    print(f"wrote server priv -> {args.priv}, pub -> {args.pub}")


def cmd_init(args):
    sdk = _make_sdk(args)
    out = {
        "device_id_hex": sdk.device_id.hex(),
        "device_pubkey_b64": base64.b64encode(sdk.device_pubkey).decode(),
    }
    print(json.dumps(out, indent=2))


def cmd_enroll(args):
    sdk = _make_sdk(args)
    frames = _frames_from_paths(args.images)
    tmpl = sdk.enroll(frames, target_good_frames=min(5, len(frames)))
    _save_template_json(tmpl, args.out)
    print(f"enrolled -> {args.out}  quality={tmpl.quality_score:.3f}")


def cmd_issue_bundle(args):
    server_priv = SigningKey(base64.b64decode(_read_text(args.server_privkey)))
    device_id = bytes.fromhex(_read_text(args.device_id_hex))
    device_pub = base64.b64decode(_read_text(args.device_pubkey))
    subjects: List[GallerySubject] = []
    for sid_path in args.subject:
        sid, path = sid_path.split("=", 1)
        t = _load_template_json(path)
        subjects.append(GallerySubject(subject_id=sid, embedding=t.embedding))
    now = int(time.time())
    raw = issue_bundle(
        subjects=subjects,
        site_id=args.site_id,
        issued_at=now,
        expires_at=now + args.ttl_days * 86400,
        grace=args.grace,
        device_id=device_id,
        device_pubkey=device_pub,
        signing_key=server_priv,
    )
    Path(args.out).write_bytes(raw)
    print(f"issued bundle ({len(subjects)} subjects, {len(raw)} bytes) -> {args.out}")


def cmd_verify(args):
    sdk = _make_sdk(args)
    tmpl = _load_template_json(args.template)
    frames = _frames_from_paths(args.images)
    pol = VerifyPolicy(args.policy)
    r = sdk.verify(tmpl, frames, policy=pol)
    print(json.dumps(
        {
            "match": r.match, "score": round(r.score, 4),
            "liveness_mode": r.liveness_mode.value,
            "liveness_score": round(r.liveness_score, 4),
            "quality_score": round(r.quality_score, 4),
            "reasons": [c.value for c in r.reason_codes],
        },
        indent=2,
    ))


def cmd_identify(args):
    sdk = _make_sdk(args)
    raw = Path(args.bundle).read_bytes()
    sdk.ingest_bundle(GalleryBundle(raw=raw), site_id=args.site_id)
    frames = _frames_from_paths(args.images)
    pol = IdentifyPolicy(args.policy)
    r = sdk.identify(GalleryBundle(raw=raw), frames, site_id=args.site_id, policy=pol)
    print(json.dumps(
        {
            "match": r.match,
            "top_k": [{"subject_id": h.subject_id, "score": round(h.score, 4)} for h in r.top_k],
            "liveness_mode": r.liveness_mode.value,
            "liveness_score": round(r.liveness_score, 4),
            "quality_score": round(r.quality_score, 4),
            "reasons": [c.value for c in r.reason_codes],
        },
        indent=2,
    ))


def cmd_liveness(args):
    sdk = _make_sdk(args)
    frames = _frames_from_paths(args.images)
    r = sdk.liveness_only(frames, mode=LivenessMode(args.mode))
    print(json.dumps({
        "real": r.real, "score": round(r.score, 4),
        "mode": r.mode.value,
        "reasons": [c.value for c in r.reason_codes],
    }, indent=2))


def cmd_inventory(args):
    sdk = _make_sdk(args)
    inv = sdk.get_data_inventory()
    print(json.dumps(inv.__dict__, indent=2))


# ─────────────────────────────────────────────────────────────────────
# Wiring
# ─────────────────────────────────────────────────────────────────────


def _common(p):
    p.add_argument("--model-dir", default="models")
    p.add_argument("--home", default=None,
                   help="override DATALAKE_FACE_HOME (default: ~/.datalake_face)")
    p.add_argument("--server-pubkey", required=True,
                   help="path to server Ed25519 pubkey (base64)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="datalake-face")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("server-keygen", help="emit an Ed25519 signing keypair")
    p.add_argument("--priv", required=True)
    p.add_argument("--pub", required=True)
    p.set_defaults(func=cmd_server_keygen)

    p = sub.add_parser("init", help="print device identity")
    _common(p); p.set_defaults(func=cmd_init)

    p = sub.add_parser("enroll", help="enroll one person")
    _common(p)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_enroll)

    p = sub.add_parser("issue-bundle", help="server-side: build a signed gallery bundle")
    p.add_argument("--server-privkey", required=True)
    p.add_argument("--device-id-hex", required=True, help="file containing 64 hex chars")
    p.add_argument("--device-pubkey", required=True, help="file containing base64 X25519 pubkey")
    p.add_argument("--site-id", required=True)
    p.add_argument("--ttl-days", type=int, default=30)
    p.add_argument("--grace", action="store_true")
    p.add_argument("--subject", action="append", required=True,
                   help="repeated: subjectId=template.json")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_issue_bundle)

    p = sub.add_parser("verify", help="1:1 verify")
    _common(p)
    p.add_argument("--template", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--policy", default="standard", choices=["standard", "strict", "loose"])
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("identify", help="1:N identify")
    _common(p)
    p.add_argument("--bundle", required=True)
    p.add_argument("--site-id", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--policy", default="standard", choices=["standard", "strict", "loose"])
    p.set_defaults(func=cmd_identify)

    p = sub.add_parser("liveness", help="passive/active liveness on one capture")
    _common(p)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--mode", default="hybrid", choices=["passive", "active", "hybrid"])
    p.set_defaults(func=cmd_liveness)

    p = sub.add_parser("inventory")
    _common(p); p.set_defaults(func=cmd_inventory)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
