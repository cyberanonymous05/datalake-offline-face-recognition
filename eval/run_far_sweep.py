#!/usr/bin/env python3
"""
Large-impostor FAR sweep on LFW (BLUFR-style protocol).

The standard LFW 6000-pair protocol has only 3000 impostor pairs, so it
cannot resolve FAR below ~3.3e-4. To actually measure FAR <= 1e-5 we
need >= 1e6 impostor pairs. We get them by embedding every LFW image
once and sampling a large set of cross-identity pairs — the same
methodology behind BLUFR (Benchmark of Large-scale Unconstrained Face
Recognition, Liao et al. 2014), which was built precisely because the
6000-pair protocol saturates above 1e-3.

Pipeline per image: YuNet detect -> ArcFace 5-pt align -> 112x112 ->
INT8 MobileFaceNet -> 512-d L2-normalized embedding. Identical to the
6000-pair run, just over the whole gallery.

Outputs TAR at FAR = 1e-2 .. 1e-6, plus EER and the operating
thresholds. Embeddings are cached so re-runs are instant.
"""

from __future__ import annotations

import json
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
from datalake_face.recognizer import load_recognizer  # noqa: E402

LFW_DIR = HERE / "datasets" / "lfw" / "lfw-deepfunneled"
CACHE = HERE / "datasets" / "lfw" / ".embeddings_cache.npz"
REPORT = HERE / "reports" / "far_sweep.json"

N_IMPOSTOR_TARGET = 2_000_000   # resolves FAR down to ~1e-6 (20 FAs at 1e-5)
MAX_GENUINE_PER_ID = 50         # cap so heavily-photographed people don't dominate
SEED = 42


def embed_all():
    detector = FaceDetector(model_dir=str(ROOT / "models"), allow_download=False)
    rec = load_recognizer(str(ROOT / "models"))
    if getattr(rec, "is_fallback", False):
        raise SystemExit("ERROR: real recognizer required; fallback is loaded. "
                         "Drop a real model into models/.")
    print(f"recognizer: {getattr(rec, 'model_path', '?')}", flush=True)

    ids = sorted([d for d in LFW_DIR.iterdir() if d.is_dir()])
    id_to_idx = {d.name: i for i, d in enumerate(ids)}

    # Resumable checkpoint: this environment kills a single process at
    # ~140s, so embed in chunks. Each invocation resumes from the last
    # checkpoint and embeds until the time budget, then saves. Run
    # repeatedly until it reports COMPLETE.
    ckpt = CACHE.with_suffix(".partial.npz")
    embs, labels = [], []
    start_id = 0
    if ckpt.exists():
        c = np.load(ckpt)
        embs = list(c["E"])
        labels = list(c["L"])
        start_id = int(c["next_id"])
        print(f"resume: {len(embs)} imgs cached, from identity {start_id}", flush=True)

    n_skip = 0
    t0 = time.time()
    time_budget_s = 110.0   # stay under the ~140s process kill
    di = start_id
    for di in range(start_id, len(ids)):
        d = ids[di]
        for img_path in sorted(d.glob("*.jpg")):
            img = cv2.imread(str(img_path))
            if img is None:
                n_skip += 1
                continue
            det = detector.detect_largest(img)
            if det is None:
                n_skip += 1
                continue
            aligned = align_arcface(img, det.landmarks)
            embs.append(rec.embed(aligned).astype(np.float32))
            labels.append(id_to_idx[d.name])
        if (di + 1) % 500 == 0:
            print(f"  {di+1}/{len(ids)} identities, {len(embs)} imgs, "
                  f"{time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > time_budget_s and di + 1 < len(ids):
            np.savez(ckpt, E=np.stack(embs).astype(np.float32),
                     L=np.asarray(labels, dtype=np.int32), next_id=di + 1)
            print(f"CHECKPOINT at identity {di+1}/{len(ids)} "
                  f"({len(embs)} imgs); re-run to continue", flush=True)
            raise SystemExit(3)

    E = np.stack(embs).astype(np.float32)
    L = np.asarray(labels, dtype=np.int32)
    np.savez(CACHE, E=E, L=L)
    if ckpt.exists():
        ckpt.unlink()
    print(f"COMPLETE: embedded {len(embs)} imgs in {time.time()-t0:.0f}s "
          f"(+resumed); cache -> {CACHE.name}", flush=True)
    return E, L


def build_pairs(E, L):
    rng = np.random.default_rng(SEED)
    N = len(E)

    # Genuine pairs: same identity, capped per id for balance.
    by_id = defaultdict(list)
    for i, lab in enumerate(L):
        by_id[int(lab)].append(i)
    g_a, g_b = [], []
    for lab, idxs in by_id.items():
        if len(idxs) < 2:
            continue
        pairs = [(idxs[a], idxs[b])
                 for a in range(len(idxs)) for b in range(a + 1, len(idxs))]
        if len(pairs) > MAX_GENUINE_PER_ID:
            sel = rng.choice(len(pairs), MAX_GENUINE_PER_ID, replace=False)
            pairs = [pairs[k] for k in sel]
        for a, b in pairs:
            g_a.append(a); g_b.append(b)
    g_a = np.asarray(g_a); g_b = np.asarray(g_b)

    # Impostor pairs: random cross-identity, oversample then filter.
    over = int(N_IMPOSTOR_TARGET * 2.2)
    ia = rng.integers(0, N, size=over)
    ib = rng.integers(0, N, size=over)
    keep = L[ia] != L[ib]
    ia, ib = ia[keep][:N_IMPOSTOR_TARGET], ib[keep][:N_IMPOSTOR_TARGET]
    return (g_a, g_b), (ia, ib)


def cos(E, a, b):
    # E rows are L2-normalized already, so dot == cosine.
    return np.sum(E[a] * E[b], axis=1)


def tar_at_far(gen, imp_sorted_desc, far):
    n = len(imp_sorted_desc)
    k = int(round(far * n))
    if k < 1:
        return None, None, True  # below resolution
    thr = float(imp_sorted_desc[k - 1])
    tar = float(np.mean(gen >= thr))
    return tar, thr, False


def main():
    if CACHE.exists():
        d = np.load(CACHE)
        E, L = d["E"], d["L"]
        print(f"loaded cached embeddings: {E.shape}", flush=True)
    else:
        E, L = embed_all()

    (g_a, g_b), (i_a, i_b) = build_pairs(E, L)
    gen = cos(E, g_a, g_b)
    imp = cos(E, i_a, i_b)
    imp_desc = np.sort(imp)[::-1]

    print(f"\ngenuine pairs:  {len(gen):>9,}  mean={gen.mean():.4f}", flush=True)
    print(f"impostor pairs: {len(imp):>9,}  mean={imp.mean():.4f}", flush=True)

    results = {}
    for far in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        tar, thr, approx = tar_at_far(gen, imp_desc, far)
        results[f"tar_at_far_{far:.0e}"] = tar
        results[f"thr_at_far_{far:.0e}"] = thr
        tag = " (below resolution)" if approx else ""
        if tar is not None:
            print(f"  TAR @ FAR={far:.0e}:  {tar*100:6.2f} %   "
                  f"(thr={thr:.4f}){tag}", flush=True)
        else:
            print(f"  TAR @ FAR={far:.0e}:  n/a{tag}", flush=True)

    # EER: scan thresholds; find where FAR == FRR.
    grid = np.linspace(min(gen.min(), imp.min()), max(gen.max(), imp.max()), 2000)
    best = None
    for t in grid:
        far_t = float(np.mean(imp >= t))
        frr_t = float(np.mean(gen < t))
        d = abs(far_t - frr_t)
        if best is None or d < best[0]:
            best = (d, 0.5 * (far_t + frr_t), t)
    eer = best[1]
    results["eer"] = eer
    results["n_genuine"] = int(len(gen))
    results["n_impostor"] = int(len(imp))
    print(f"  EER: {eer*100:.3f} %", flush=True)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "ts": int(time.time()),
        "suite": "lfw-far-sweep",
        "protocol": "BLUFR-style all-pairs over LFW gallery",
        "results": results,
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {REPORT}", flush=True)


if __name__ == "__main__":
    main()
