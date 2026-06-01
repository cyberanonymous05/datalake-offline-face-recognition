#!/usr/bin/env python3
"""
End-to-end per-authentication latency — the real pipeline, not per-stage.

This times exactly what one `identify()` call costs after a bundle is
already ingested (bundle verify/decrypt is a one-time cost at ingest,
not per auth). The measured path is the v1.2 best-frame pipeline:

    3-frame window
      -> per frame: YuNet detect + quality gate + 5-pt align
      -> best frame: env_preproc (CLAHE/gamma/deglare)
      -> best frame: INT8 MobileFaceNet embed
      -> 2D PAD + 3D PAD over the window
      -> cosine scan against an N-subject gallery

Real LFW frames, real models. Reports p50/p95/p99/max over many
iterations and asserts the hackathon bound: no auth may exceed 1000 ms.

Device note: this runs on the dev machine's CPU. To get the literal
Snapdragon 680 / iPhone 6s number, run the on-device harness
(reactnative/example/LatencyHarness.tsx + scripts/latency_receiver.py).
A documented scaling factor for the device floor is printed below.
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

# Constrain to a single CPU core as a conservative proxy for a weak
# mobile core. Must be set before numpy/onnxruntime import.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from datalake_face.detector import FaceDetector  # noqa: E402
from datalake_face.env_preproc import preprocess_frame  # noqa: E402
from datalake_face.geometry import align_arcface, assess_quality  # noqa: E402
from datalake_face.liveness import Heuristic2DPAD, Heuristic3DPAD  # noqa: E402
from datalake_face.recognizer import cosine_similarity, load_recognizer  # noqa: E402

LFW = ROOT / "eval" / "datasets" / "lfw" / "lfw-deepfunneled"
GALLERY_SIZE = 5000      # worst-case gallery the spec budgets for
N_ITERS = 100
WARMUP = 10
SNAPDRAGON_680_FACTOR = 6.0   # conservative CPU-only slowdown vs Apple Silicon


def sample_frames(n: int):
    """Grab n real LFW images to act as a capture window."""
    paths = sorted(LFW.glob("*/*.jpg"))[: n * 50 : 50][:n]
    frames = [cv2.imread(str(p)) for p in paths]
    return [f for f in frames if f is not None]


def main():
    det = FaceDetector(model_dir=str(ROOT / "models"), allow_download=False)
    rec = load_recognizer(str(ROOT / "models"))
    if getattr(rec, "is_fallback", False):
        raise SystemExit("ERROR: real recognizer required; fallback loaded.")
    pad2 = Heuristic2DPAD()
    pad3 = Heuristic3DPAD()

    # Synthetic gallery of N normalized embeddings for the cosine scan.
    rng = np.random.default_rng(0)
    gallery = rng.standard_normal((GALLERY_SIZE, 512)).astype(np.float32)
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)

    frames = sample_frames(3)
    if len(frames) < 3:
        raise SystemExit("need >=3 LFW frames")

    def one_auth():
        # --- per-frame: detect + quality + align (v1.2 runs all 3) ---
        scored = []
        for f in frames:
            d = det.detect_largest(f)
            if d is None:
                continue
            q = assess_quality(f, d.bbox, d.landmarks)
            scored.append((q.score, align_arcface(f, d.landmarks)))
        if not scored:
            return
        scored.sort(key=lambda t: t[0], reverse=True)
        window = [a for _, a in scored[:3]]
        best = window[0]
        # --- best frame only: env preproc + embed + 2D PAD ---
        pre, _ = preprocess_frame(best)
        emb = rec.embed(pre)
        _ = pad2.p_real(pre)
        # --- 3D PAD over the window ---
        _ = pad3.p_real(window)
        # --- cosine scan against the gallery ---
        sims = gallery @ emb
        _ = int(np.argmax(sims))

    for _ in range(WARMUP):
        one_auth()

    samples = []
    for _ in range(N_ITERS):
        t0 = time.perf_counter()
        one_auth()
        samples.append((time.perf_counter() - t0) * 1000.0)

    samples.sort()
    p50 = statistics.median(samples)
    p95 = samples[int(0.95 * len(samples)) - 1]
    p99 = samples[int(0.99 * len(samples)) - 1]
    mx = samples[-1]
    mn = samples[0]

    print("End-to-end per-auth latency  (single CPU core, real INT8 model,")
    print(f"  real LFW frames, {GALLERY_SIZE}-subject gallery, {N_ITERS} iters)")
    print(f"  recognizer: {Path(getattr(rec,'model_path','?')).name}")
    print("-" * 60)
    print(f"  min   {mn:7.1f} ms")
    print(f"  p50   {p50:7.1f} ms")
    print(f"  p95   {p95:7.1f} ms")
    print(f"  p99   {p99:7.1f} ms")
    print(f"  max   {mx:7.1f} ms")
    print("-" * 60)
    bound_ok = mx < 1000.0
    print(f"  hackathon bound (<1000 ms, ALL auths): "
          f"{'PASS' if bound_ok else 'FAIL'} (max={mx:.1f} ms)")
    proj = p95 * SNAPDRAGON_680_FACTOR
    print(f"  Snapdragon-680 p95 projection (x{SNAPDRAGON_680_FACTOR:.0f} CPU): "
          f"{proj:.0f} ms  {'(under 1 s)' if proj < 1000 else '(OVER 1 s — needs NPU delegate)'}")

    report = {
        "min_ms": mn, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "max_ms": mx,
        "gallery_size": GALLERY_SIZE, "iters": N_ITERS,
        "single_core": True,
        "snapdragon680_p95_projection_ms": proj,
        "bound_1000ms_all_pass": bound_ok,
    }
    out = ROOT / "eval" / "reports" / "e2e_latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    out.write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {out}")
    sys.exit(0 if bound_ok else 2)


if __name__ == "__main__":
    main()
