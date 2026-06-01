#!/usr/bin/env python3
"""
Measured INT8 / FP16 / FP32 precision frontier (criterion-1: compression).

WHAT THIS IS (and is NOT):
  This frontier measures the *compression technique* (FP32 -> FP16 -> INT8
  dynamic quant) on a validated REFERENCE backbone: the foamliu
  MobileFaceNet, 128-d. It is NOT the shipped recognizer.

  The shipped recognizer (models/mobilefacenet.onnx) is a 512-d FP16 model
  (6.5 MB; LFW 98.7% / EER 1.70% in eval/reports/far_sweep.json). We could
  not produce a clean INT8 of the shipped graph here: there is no 512-d FP32
  source on disk, and dynamic-quantizing the shipped FP16 graph fails on its
  Cast nodes (ORT `InsertedPrecisionFreeCast` limitation). A real INT8 of the
  shipped model needs the original FP32 export and is the documented
  mobile-NPU option (see shipped_model_note in the report).

PROTOCOL (so drift is well defined):
  1. Fixed, deterministic LFW subset: identities sorted by name, take the
     first N that have >=2 jpgs until <= ~1500 images (identities capped).
  2. Detect + ArcFace-align each subset image ONCE; cache the 112x112 crop
     and its identity label in memory (skip images with no detected face).
     All three models embed this identical crop set.
  3. For each precision {fp32, fp16, int8}: load via ONNXRecognizer, embed
     every cached crop (timing each embed), keep the (M, D) matrix.
  4. Per model: size, LFW best-threshold accuracy + EER over a shared set of
     genuine / DISTINCT-impostor index pairs, median ms/embed, and cosine
     drift vs the FP32 row (fp32 drift == 0 by construction).

Reproduce the three artifacts (do not regenerate for this eval; they exist):
  python3 scripts/quantize_recognizer.py \
      --in  .build/weights/MobileFaceNet/weights/MobileFaceNet.onnx \
      --out .build/weights/frontier/mbf128_fp32.onnx          # (copy/export)
  python3 scripts/quantize_recognizer.py --fp16 \
      --in  .build/weights/frontier/mbf128_fp32.onnx \
      --out .build/weights/frontier/mbf128_fp16.onnx
  python3 scripts/quantize_recognizer.py \
      --in  .build/weights/frontier/mbf128_fp32.onnx \
      --out .build/weights/frontier/mbf128_int8.onnx

Run:  DLF_NO_MEM_ARENA=1 python3 eval/run_precision_frontier.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from datalake_face.detector import FaceDetector  # noqa: E402
from datalake_face.geometry import align_arcface  # noqa: E402
from datalake_face.recognizer import ONNXRecognizer  # noqa: E402

LFW_DIR = HERE / "datasets" / "lfw" / "lfw-deepfunneled"
REPORT = HERE / "reports" / "precision_frontier.json"
FRONTIER = ROOT / ".build" / "weights" / "frontier"

MODELS = {
    "fp32": FRONTIER / "mbf128_fp32.onnx",
    "fp16": FRONTIER / "mbf128_fp16.onnx",
    "int8": FRONTIER / "mbf128_int8.onnx",
}

# Bounded, deterministic subset.
MAX_IDENTITIES = 40        # cap identities (spec)
MAX_IMAGES = 1500          # also cap total images (spec)
MAX_GENUINE_PER_ID = 50    # balance heavily-photographed identities
N_IMPOSTOR_TARGET = 50_000  # DISTINCT cross-id pairs (capped to availability)
ACC_GRID = 400             # threshold grid points for best-threshold accuracy
EER_GRID = 2000
SEED = 7

BACKBONE = "MobileFaceNet (foamliu reference, 128-d) — NOT the shipped 512-d model"
SHIPPED_NOTE = (
    "Shipped recognizer is 512-d FP16 (6.5MB), LFW 98.7%/EER 1.70% "
    "(eval/reports/far_sweep.json). A clean INT8 of the shipped FP16 graph "
    "is not reproducible here (ONNX Cast-node limitation in dynamic quant); "
    "it requires the original FP32 export and is the documented mobile-NPU "
    "option."
)
REPRO = (
    "scripts/quantize_recognizer.py [--fp16] --in "
    ".build/weights/MobileFaceNet/weights/MobileFaceNet.onnx --out ..."
)


# ---------------------------------------------------------------------------
# Metric helpers (unit-tested in tests/test_precision_frontier.py).
# ---------------------------------------------------------------------------
def best_threshold_accuracy(gen: np.ndarray, imp: np.ndarray,
                            grid_points: int = ACC_GRID):
    """Best balanced verification accuracy over a threshold grid.

    Same approach as eval/run_indian_eval.py: accept a pair if its cosine
    score >= threshold; accuracy = (#genuine accepted + #impostor rejected)
    / total, maximised over a linear grid spanning all observed scores.
    Returns (accuracy, threshold).
    """
    gen = np.asarray(gen, dtype=np.float64)
    imp = np.asarray(imp, dtype=np.float64)
    allscores = np.concatenate([gen, imp])
    ng, ni = len(gen), len(imp)
    best_acc, best_thr = 0.0, 0.0
    for t in np.linspace(allscores.min(), allscores.max(), grid_points):
        acc = (np.mean(gen >= t) * ng + np.mean(imp < t) * ni) / (ng + ni)
        if acc > best_acc:
            best_acc, best_thr = float(acc), float(t)
    return best_acc, best_thr


def equal_error_rate(gen: np.ndarray, imp: np.ndarray,
                     grid_points: int = EER_GRID) -> float:
    """EER: scan thresholds, return 0.5*(FAR+FRR) where |FAR-FRR| is min."""
    gen = np.asarray(gen, dtype=np.float64)
    imp = np.asarray(imp, dtype=np.float64)
    lo = min(gen.min(), imp.min())
    hi = max(gen.max(), imp.max())
    best = None
    for t in np.linspace(lo, hi, grid_points):
        far_t = float(np.mean(imp >= t))
        frr_t = float(np.mean(gen < t))
        d = abs(far_t - frr_t)
        if best is None or d < best[0]:
            best = (d, 0.5 * (far_t + frr_t))
    return best[1]


def cosine_drift(emb_model: np.ndarray, emb_ref: np.ndarray) -> float:
    """1 - mean_i cos(emb_model[i], emb_ref[i]).

    Rows are L2-normalized, so the per-row dot is the cosine. 0.0 means the
    model reproduces the reference embeddings exactly (e.g. ref vs itself).
    """
    emb_model = np.asarray(emb_model, dtype=np.float64)
    emb_ref = np.asarray(emb_ref, dtype=np.float64)
    per_row = np.sum(emb_model * emb_ref, axis=1)
    return float(1.0 - per_row.mean())


# ---------------------------------------------------------------------------
# Subset selection + shared crop cache.
# ---------------------------------------------------------------------------
def select_subset_images():
    """Deterministic list of (image_path, identity_label) for the subset."""
    ids = sorted([d for d in LFW_DIR.iterdir() if d.is_dir()])
    selected = []          # (path, label_index)
    n_ids = 0
    for d in ids:
        if n_ids >= MAX_IDENTITIES:
            break
        files = sorted(d.glob("*.jpg"))
        if len(files) < 2:
            continue
        label = n_ids
        for f in files:
            if len(selected) >= MAX_IMAGES:
                break
            selected.append((f, label))
        n_ids += 1
        if len(selected) >= MAX_IMAGES:
            break
    return selected, n_ids


def build_crop_cache(selected):
    """Detect + align each subset image ONCE; return (crops, labels).

    crops: list of 112x112 BGR uint8 arrays. labels: parallel int list.
    Images with no detected face are skipped (so all models see the same
    set of successfully-aligned crops).
    """
    detector = FaceDetector(model_dir=str(ROOT / "models"), allow_download=False)
    crops, labels = [], []
    skip = 0
    t0 = time.perf_counter()
    for path, label in selected:
        img = cv2.imread(str(path))
        if img is None:
            skip += 1
            continue
        det = detector.detect_largest(img)
        if det is None:
            skip += 1
            continue
        crops.append(align_arcface(img, det.landmarks))
        labels.append(label)
    print(f"detect+align: {len(crops)} crops cached "
          f"({skip} skipped, no face) in {time.perf_counter()-t0:.1f}s",
          flush=True)
    return crops, np.asarray(labels, dtype=np.int32)


def embed_with(model_path: Path, crops):
    """Embed every cached crop; return (M,D) matrix and per-embed ms list."""
    rec = ONNXRecognizer(str(model_path))
    rows, times_ms = [], []
    for crop in crops:
        t0 = time.perf_counter()
        e = rec.embed(crop)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        rows.append(e.astype(np.float32))
    embs = np.stack(rows).astype(np.float32)
    return embs, times_ms


# ---------------------------------------------------------------------------
# Shared genuine / DISTINCT-impostor index pairs (same for all models).
# ---------------------------------------------------------------------------
def build_pairs(labels: np.ndarray):
    rng = np.random.default_rng(SEED)
    by_id = defaultdict(list)
    for i, lab in enumerate(labels):
        by_id[int(lab)].append(i)

    # Genuine pairs, capped per identity for balance.
    g_a, g_b = [], []
    for lab, idxs in sorted(by_id.items()):
        if len(idxs) < 2:
            continue
        pairs = [(idxs[a], idxs[b])
                 for a in range(len(idxs)) for b in range(a + 1, len(idxs))]
        if len(pairs) > MAX_GENUINE_PER_ID:
            sel = rng.choice(len(pairs), MAX_GENUINE_PER_ID, replace=False)
            pairs = [pairs[k] for k in sel]
        for a, b in pairs:
            g_a.append(a); g_b.append(b)

    # Impostor pairs: DISTINCT cross-identity (unordered, no self, no dupes).
    # Oversample (i, j) then dedupe; cap to availability so we never inflate
    # FAR by repeating the same pair (cf. the distinct-pairs fix in
    # eval/run_fusion_far.py history).
    N = len(labels)
    seen = set()
    i_a, i_b = [], []
    attempts = 0
    max_attempts = N_IMPOSTOR_TARGET * 40 + 1000
    while len(i_a) < N_IMPOSTOR_TARGET and attempts < max_attempts:
        block = max(N_IMPOSTOR_TARGET, 2048)
        ia = rng.integers(0, N, size=block)
        ib = rng.integers(0, N, size=block)
        attempts += block
        for a, b in zip(ia.tolist(), ib.tolist()):
            if a == b or labels[a] == labels[b]:
                continue
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            seen.add(key)
            i_a.append(key[0]); i_b.append(key[1])
            if len(i_a) >= N_IMPOSTOR_TARGET:
                break
    return (np.asarray(g_a), np.asarray(g_b)), \
           (np.asarray(i_a), np.asarray(i_b))


def cos_pairs(E: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(E[a] * E[b], axis=1)


def main():
    if not LFW_DIR.exists():
        raise SystemExit(f"LFW not found at {LFW_DIR}")
    for name, p in MODELS.items():
        if not p.exists():
            raise SystemExit(f"missing frontier artifact: {name} -> {p}")

    t_start = time.perf_counter()
    selected, n_ids = select_subset_images()
    print(f"subset: {n_ids} identities, {len(selected)} images (pre-detect)",
          flush=True)

    crops, labels = build_crop_cache(selected)
    if len(crops) < 4:
        raise SystemExit("too few aligned crops; aborting")

    (g_a, g_b), (i_a, i_b) = build_pairs(labels)
    print(f"pairs: {len(g_a)} genuine, {len(i_a)} distinct impostor", flush=True)
    if len(g_a) == 0 or len(i_a) == 0:
        raise SystemExit("no genuine or no impostor pairs; aborting")

    # Embed with every model over the identical crop cache.
    embs = {}
    rows = {}
    for name, path in MODELS.items():
        E, times_ms = embed_with(path, crops)
        embs[name] = E
        rows[name] = {
            "size_mb": round(os.path.getsize(path) / 1e6, 3),
            "ms_per_embed": round(float(np.median(times_ms)), 3),
        }
        print(f"  {name}: embedded {E.shape[0]}x{E.shape[1]}, "
              f"median {rows[name]['ms_per_embed']:.2f} ms/embed", flush=True)

    ref = embs["fp32"]
    for name in MODELS:
        E = embs[name]
        gen = cos_pairs(E, g_a, g_b)
        imp = cos_pairs(E, i_a, i_b)
        acc, thr = best_threshold_accuracy(gen, imp)
        eer = equal_error_rate(gen, imp)
        drift = cosine_drift(E, ref)  # fp32 vs fp32 == 0.0 by construction
        drift = round(drift, 6)
        if drift == 0.0:
            drift = 0.0  # snap signed zero (-0.0) to +0.0 for clean JSON
        rows[name].update({
            "lfw_accuracy": round(acc, 4),
            "best_threshold": round(thr, 4),
            "eer": round(eer, 4),
            "genuine_mean": round(float(gen.mean()), 4),
            "impostor_mean": round(float(imp.mean()), 4),
            "cosine_drift_vs_fp32": drift,
        })
        print(f"  {name}: acc={acc*100:.2f}%  EER={eer*100:.3f}%  "
              f"drift={drift:.6f}  (gen {gen.mean():.3f} / imp {imp.mean():.3f})",
              flush=True)

    report = {
        "suite": "precision-frontier",
        "backbone": BACKBONE,
        "subset": {
            "n_identities": int(n_ids),
            "n_images": int(len(crops)),
            "n_genuine": int(len(g_a)),
            "n_impostor": int(len(i_a)),
        },
        "rows": {k: rows[k] for k in ("fp32", "fp16", "int8")},
        "shipped_model_note": SHIPPED_NOTE,
        "repro": REPRO,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {REPORT}", flush=True)
    print(f"total wall time: {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
