#!/usr/bin/env python3
"""
Indian-demographics verification eval.

Same pipeline and protocol as the LFW runs (YuNet detect -> ArcFace
5-pt align -> INT8 MobileFaceNet -> cosine), but over a real Indian
face dataset (Bollywood celebrities, identity-foldered, colour). This
directly answers "does the recognizer work on Indian faces?" with a
measured TAR@FAR / EER on Indian identities only — not an assumption.

Protocol:
  * embed every image (cache to disk)
  * genuine  = all same-identity pairs (capped per id for balance)
  * impostor = sampled cross-identity pairs
  * report accuracy (best threshold), EER, TAR @ FAR = 1e-2..1e-4
    (FAR floor is set by the number of impostor pairs available)

Dataset license: research-only (same status as LFW) — fine for
benchmarking, flagged for production in LICENSES/THIRD_PARTY.md.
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

DATA = HERE / "datasets" / "bollywood_raw" / "raw" / "image_folders" / "auto" / "Bollywood_celeb_face_localized"
CACHE = HERE / "datasets" / "bollywood_raw" / ".embeddings_cache.npz"
REPORT = HERE / "reports" / "indian_eval.json"

MAX_GENUINE_PER_ID = 200
N_IMPOSTOR_TARGET = 1_000_000
SEED = 11


def embed_all():
    detector = FaceDetector(model_dir=str(ROOT / "models"), allow_download=False)
    rec = load_recognizer(str(ROOT / "models"))
    if getattr(rec, "is_fallback", False):
        raise SystemExit("ERROR: real recognizer required.")
    ids = sorted([d for d in DATA.iterdir() if d.is_dir()])
    id_to_idx = {d.name: i for i, d in enumerate(ids)}
    embs, labels = [], []
    n = skip = 0
    t0 = time.time()
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    for d in ids:
        files = []
        for e in exts:
            files += list(d.glob(e))
        for img_path in sorted(set(files)):
            img = cv2.imread(str(img_path))
            if img is None:
                skip += 1; continue
            det = detector.detect_largest(img)
            if det is None:
                skip += 1; continue
            embs.append(rec.embed(align_arcface(img, det.landmarks)).astype(np.float32))
            labels.append(id_to_idx[d.name])
            n += 1
    E = np.stack(embs).astype(np.float32)
    L = np.asarray(labels, dtype=np.int32)
    np.savez(CACHE, E=E, L=L, names=np.array([d.name for d in ids]))
    print(f"embedded {n} imgs across {len(ids)} identities "
          f"({skip} skipped, no face) in {time.time()-t0:.0f}s", flush=True)
    return E, L


def main():
    if not DATA.exists():
        raise SystemExit(f"dataset not found at {DATA}")
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=True)
        E, L = d["E"], d["L"]
        print(f"loaded cached embeddings: {E.shape}", flush=True)
    else:
        E, L = embed_all()

    by_id = defaultdict(list)
    for i, lab in enumerate(L):
        by_id[int(lab)].append(i)
    n_ids = len([k for k, v in by_id.items() if len(v) >= 2])
    print(f"identities with >=2 images: {n_ids}", flush=True)

    rng = np.random.default_rng(SEED)
    # Genuine pairs (capped per identity).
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
    g_a, g_b = np.asarray(g_a), np.asarray(g_b)

    # Impostor pairs (cross-identity).
    N = len(E)
    over = int(N_IMPOSTOR_TARGET * 3)
    ia = rng.integers(0, N, size=over)
    ib = rng.integers(0, N, size=over)
    keep = L[ia] != L[ib]
    ia, ib = ia[keep][:N_IMPOSTOR_TARGET], ib[keep][:N_IMPOSTOR_TARGET]

    gen = np.sum(E[g_a] * E[g_b], axis=1)
    imp = np.sum(E[ia] * E[ib], axis=1)
    imp_desc = np.sort(imp)[::-1]

    print(f"\ngenuine pairs:  {len(gen):>9,}  mean={gen.mean():.4f}", flush=True)
    print(f"impostor pairs: {len(imp):>9,}  mean={imp.mean():.4f}", flush=True)

    # Accuracy at best threshold.
    best_acc, best_thr = 0.0, 0.0
    allscores = np.concatenate([gen, imp])
    for t in np.linspace(allscores.min(), allscores.max(), 400):
        acc = (np.mean(gen >= t) * len(gen) + np.mean(imp < t) * len(imp)) / (len(gen) + len(imp))
        if acc > best_acc:
            best_acc, best_thr = float(acc), float(t)

    results = {
        "n_identities_total": int(len(by_id)),
        "n_identities_usable": int(n_ids),
        "n_genuine": int(len(gen)),
        "n_impostor": int(len(imp)),
        "accuracy_best_threshold": best_acc,
        "best_threshold": best_thr,
        "genuine_mean": float(gen.mean()),
        "impostor_mean": float(imp.mean()),
    }
    far_floor = 1.0 / len(imp)
    for far in (1e-2, 1e-3, 1e-4, 1e-5):
        k = int(round(far * len(imp_desc)))
        if k < 1:
            results[f"tar_at_far_{far:.0e}"] = None
            continue
        thr = float(imp_desc[k - 1])
        results[f"tar_at_far_{far:.0e}"] = float(np.mean(gen >= thr))
        results[f"thr_at_far_{far:.0e}"] = thr
    # EER.
    grid = np.linspace(allscores.min(), allscores.max(), 2000)
    best = None
    for t in grid:
        far_t = float(np.mean(imp >= t)); frr_t = float(np.mean(gen < t))
        dd = abs(far_t - frr_t)
        if best is None or dd < best[0]:
            best = (dd, 0.5 * (far_t + frr_t))
    results["eer"] = best[1]

    print(f"\nIndian-faces verification (Bollywood celebrities):", flush=True)
    print(f"  accuracy (best thr): {best_acc*100:.2f} %", flush=True)
    print(f"  EER:                 {results['eer']*100:.3f} %", flush=True)
    for far in (1e-2, 1e-3, 1e-4, 1e-5):
        v = results.get(f"tar_at_far_{far:.0e}")
        if v is not None:
            print(f"  TAR @ FAR={far:.0e}:    {v*100:6.2f} %", flush=True)
    print(f"  (FAR floor ~{far_floor:.1e} from {len(imp):,} impostor pairs)", flush=True)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(
        {"suite": "indian-bollywood", "protocol": "all-pairs verification",
         "results": results}, indent=2))
    print(f"\nreport -> {REPORT}", flush=True)


if __name__ == "__main__":
    main()
