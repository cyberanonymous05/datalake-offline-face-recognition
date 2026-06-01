#!/usr/bin/env python3
"""
Scalability benchmark for 1:N identification.

NHAI deployment spans ~140 000 km and a national workforce. The
question that decides scalability is: how does an `identify()` call
behave as the on-device gallery grows? We measure three axes vs N:

  1. scan latency   — cosine of one probe against N gallery embeddings
  2. memory         — bytes to hold the gallery resident
  3. FAR at scale   — a 1:N identification makes N comparisons, so the
                      effective false-accept probability is ~N x the
                      per-pair FAR unless the threshold is raised.

We compare FP32 vs INT8-quantized galleries (the quantized gallery is a
4x memory win and the right answer for large on-device N).

Run: python3 scripts/profile_gallery_scan.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "eval" / "reports" / "gallery_scan.json"

SIZES = [1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000]
D = 512
ITERS = 50


def make_gallery(n: int, rng) -> np.ndarray:
    g = rng.standard_normal((n, D)).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return g


def quantize_int8(g: np.ndarray):
    """Per-vector symmetric int8 quantization of a normalized gallery.
    Returns (int8 codes, per-vector scale). Cosine ~ dequant dot."""
    scale = np.abs(g).max(axis=1, keepdims=True) / 127.0
    codes = np.round(g / scale).astype(np.int8)
    return codes, scale.astype(np.float32)


def bench_scan(scan_fn, q, iters=ITERS):
    for _ in range(5):
        scan_fn(q)
    t = []
    for _ in range(iters):
        a = time.perf_counter()
        scan_fn(q)
        t.append((time.perf_counter() - a) * 1000.0)
    t.sort()
    return t[len(t) // 2], t[int(0.95 * len(t)) - 1]


def main():
    rng = np.random.default_rng(0)
    q = make_gallery(1, rng)[0]
    rows = []
    print(f"{'N':>10} | {'fp32 scan':>18} | {'int8 scan':>18} | "
          f"{'fp32 MB':>8} | {'int8 MB':>8}")
    print("-" * 78)
    for n in SIZES:
        g = make_gallery(n, rng)

        def fp32_scan(probe, G=g):
            sims = G @ probe
            k = min(5, len(sims))
            return np.argpartition(-sims, k - 1)[:k]

        codes, scale = quantize_int8(g)

        def int8_scan(probe, C=codes, S=scale):
            # dequantize-on-the-fly dot: (codes * scale) . probe
            sims = (C.astype(np.float32) * S) @ probe
            k = min(5, len(sims))
            return np.argpartition(-sims, k - 1)[:k]

        f50, f95 = bench_scan(fp32_scan, q)
        i50, i95 = bench_scan(int8_scan, q)
        fp32_mb = g.nbytes / 1e6
        int8_mb = (codes.nbytes + scale.nbytes) / 1e6
        rows.append({
            "n": n, "fp32_scan_p50_ms": f50, "fp32_scan_p95_ms": f95,
            "int8_scan_p50_ms": i50, "int8_scan_p95_ms": i95,
            "fp32_mb": fp32_mb, "int8_mb": int8_mb,
        })
        print(f"{n:>10,} | {f50:7.2f}/{f95:7.2f} ms | "
              f"{i50:7.2f}/{i95:7.2f} ms | {fp32_mb:7.1f} | {int8_mb:7.1f}")
        del g, codes

    # FAR-at-scale: effective 1:N FAR ~ 1 - (1 - far_1to1)^N. To hold an
    # effective 1e-5, the per-pair FAR must be ~1e-5 / N -> a higher
    # threshold. Report the multiplier so policy can scale the cutoff.
    print("\nFAR-at-scale (per-pair FAR needed to hold effective 1e-5 over N):")
    far_rows = []
    for n in [100, 1_000, 10_000, 100_000]:
        per_pair = 1e-5 / n
        far_rows.append({"n": n, "per_pair_far_for_eff_1e-5": per_pair})
        print(f"  N={n:>7,}:  per-comparison FAR must be <= {per_pair:.2e}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(
        {"scan": rows, "far_at_scale": far_rows, "dim": D, "iters": ITERS},
        indent=2))
    print(f"\nreport -> {REPORT}")


if __name__ == "__main__":
    main()
