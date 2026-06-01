#!/usr/bin/env python3
"""
Profile the per-stage latency of the SDK on this machine. The numbers
here are NOT the mobile budget — they're a sanity check that the
Python reference is in the right order of magnitude. The mobile budget
in v1.1-size-budget.md projects from these.

Each stage runs 50 times after a 5-run warmup. Reports median + p95.
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2
import numpy as np

from datalake_face.detector import FaceDetector
from datalake_face.env_preproc import preprocess_frame
from datalake_face.geometry import align_arcface, assess_quality
from datalake_face.liveness import Heuristic2DPAD, Heuristic3DPAD
from datalake_face.recognizer import DeterministicFallbackRecognizer, load_recognizer


def time_op(label, fn, iters=50, warmup=5):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    p50 = statistics.median(samples)
    p95 = sorted(samples)[int(0.95 * len(samples))]
    print(f"  {label:30s}  median={p50:7.2f} ms  p95={p95:7.2f} ms")
    return p50, p95


def main():
    # Synthetic 480x640 frame (a typical front-camera capture).
    rs = np.random.RandomState(0)
    frame = (rs.rand(640, 480, 3) * 255).astype(np.uint8)

    # Stage 1: env preprocessing.
    print("Per-stage latency:")
    # v1.2 runs env_preproc ONLY on the best 112x112 aligned crop (see
    # api.py), not the full frame. Measure both so the budget is honest:
    # the 112-crop figure is what actually runs; the full-frame figure is
    # the legacy per-frame path we deliberately avoid.
    crop = (np.random.RandomState(1).rand(112, 112, 3) * 255).astype(np.uint8)
    time_op("env_preproc [112 crop, v1.2 path]", lambda: preprocess_frame(crop))
    time_op("env_preproc [480x640 legacy]", lambda: preprocess_frame(frame))

    # Stage 2: detection (load detector with a real model if present, else skip).
    models_dir = Path(__file__).resolve().parent.parent / "models"
    if (models_dir / "face_detection_yunet_2023mar.onnx").exists():
        detector = FaceDetector(model_dir=str(models_dir), allow_download=False)
        time_op("detector.detect_largest", lambda: detector.detect_largest(frame))
    else:
        print("  (detector skipped — weights not present)")

    # Stage 3: alignment + quality (operates on a 112x112 already; bench a
    # bigger image to be honest about resize cost).
    from datalake_face.geometry import FiveLandmarks
    lm = FiveLandmarks(np.array(
        [[200,300],[280,300],[240,340],[210,380],[270,380]], dtype=np.float32))
    bbox = (180.0, 270.0, 130.0, 150.0)
    time_op("assess_quality", lambda: assess_quality(frame, bbox, lm))
    time_op("align_arcface", lambda: align_arcface(frame, lm))

    # Stage 4: recognizer — load the real ONNX if present (the loader
    # logs which one was picked) else fall back. This is the stage that
    # dominates the total wall clock on mobile.
    rec = load_recognizer(str(models_dir))
    rec_label = (
        f"ONNX ({Path(getattr(rec, 'model_path', '')).name})"
        if not getattr(rec, "is_fallback", False) else "fallback"
    )
    aligned = align_arcface(frame, lm)
    time_op(f"recognizer [{rec_label}]", lambda: rec.embed(aligned))

    # Stage 5: 2D and 3D PAD heuristics.
    pad2 = Heuristic2DPAD()
    pad3 = Heuristic3DPAD()
    time_op("2d_pad (heuristic)", lambda: pad2.p_real(aligned))
    seq = [aligned for _ in range(5)]
    time_op("3d_pad (heuristic)", lambda: pad3.p_real(seq))


if __name__ == "__main__":
    main()
