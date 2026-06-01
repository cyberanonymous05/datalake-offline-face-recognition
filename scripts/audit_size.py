#!/usr/bin/env python3
"""
Audit the on-device size budget for v1.1.

Walks the models/ directory + the (optional) C++ build output and
prints a per-bucket table plus a total. Exits with code 2 if total
exceeds the budget in docs/superpowers/specs/2026-05-26-v1.1-size-budget.md.

Use:
    python3 scripts/audit_size.py
    python3 scripts/audit_size.py --apk /path/to/release.apk    # future
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Bucket → list of (label, expected path, max_mb)
BUCKETS = [
    ("Recognizer (FP16/INT8 ONNX)", [
        ("models/edgeface_s.onnx", 12.0),
        ("models/mobilefacenet_large.onnx", 12.0),
        ("models/edgeface_xs.onnx", 12.0),
        ("models/mobilefacenet.onnx", 12.0),
    ]),
    ("2D PAD",                  [("models/minifasnet_v2.onnx", 2.0)]),
    ("3D PAD",                  [("models/cdcn_tiny.onnx", 1.5)]),
    ("Detector",                [
        ("models/face_detection_yunet_2023mar.onnx", 0.5),
        ("models/blazeface_short.tflite", 0.5),
    ]),
    ("C++ core .a (per ABI)",   [("cpp/build/libdatalake_face.a", 0.6)]),
]

# Static estimates for things we don't have in this repo (TFLite, libsodium,
# OpenSSL/BoringSSL, plugin facade compiled) — used to compute total.
STATIC_ESTIMATES_MB = {
    "Native runtime (TFLite per ABI, stripped)": 2.5,
    "libsodium (per ABI, stripped)": 0.3,
    "OpenSSL/BoringSSL (per ABI, stripped)": 0.6,
    "Plugin facade (Kotlin/Swift compiled)": 0.2,
}

BUDGET_MB = 20.0


def measure_bucket(paths_with_caps):
    """Return (first existing file's size_mb, path, cap, status)."""
    for rel, cap in paths_with_caps:
        p = ROOT / rel
        if p.exists():
            size = p.stat().st_size / (1024 * 1024)
            status = "OK" if size <= cap else f"OVER (>{cap} MB)"
            return size, str(p.relative_to(ROOT)), cap, status
    # Missing — return the budget as the placeholder consumption (we'll
    # need this file eventually).
    rel, cap = paths_with_caps[0]
    return cap, f"{rel} (MISSING — counting as {cap} MB placeholder)", cap, "MISSING"


def main():
    rows = []
    total = 0.0
    any_over = False
    print(f"{'Bucket':40s} {'Size MB':>10s}  {'Status':10s}  Source")
    print("-" * 100)
    for label, paths_with_caps in BUCKETS:
        size, source, cap, status = measure_bucket(paths_with_caps)
        rows.append({"bucket": label, "size_mb": size, "source": source,
                     "status": status, "cap_mb": cap})
        if status.startswith("OVER"):
            any_over = True
        total += size
        print(f"{label:40s} {size:10.2f}  {status:10s}  {source}")
    for label, est in STATIC_ESTIMATES_MB.items():
        rows.append({"bucket": label, "size_mb": est, "source": "static estimate",
                     "status": "ESTIMATE", "cap_mb": est})
        total += est
        print(f"{label:40s} {est:10.2f}  {'EST':10s}  (static estimate)")
    print("-" * 100)
    print(f"{'TOTAL':40s} {total:10.2f}  {'BUDGET=' + str(BUDGET_MB) + ' MB':10s}")

    over_budget = total > BUDGET_MB
    report = {
        "ts": int(time.time()),
        "total_mb": total,
        "budget_mb": BUDGET_MB,
        "over_budget": over_budget,
        "any_per_bucket_over_cap": any_over,
        "rows": rows,
    }
    out = ROOT / "eval" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"size_{report['ts']}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nreport: {out_path}")

    if any_over or over_budget:
        sys.exit(2)


if __name__ == "__main__":
    main()
