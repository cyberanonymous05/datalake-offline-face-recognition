#!/usr/bin/env python3
"""
Template-fusion FAR — the SDK's REAL enroll/verify flow.

`DatalakeFace.enroll()` pools K quality-passing frames into one
L2-normalized template (see api.py). Verification then compares that
fused template against a single live probe. The 6000-pair and 2M-
impostor sweeps both used SINGLE-image templates (K=1), which is the
hardest possible case — it throws away the multi-frame robustness the
SDK actually has.

This measures TAR @ FAR with K-image enrolment fusion, reusing the
cached LFW embeddings (instant). It is faithful to deployment: every
enrolment in the field pools multiple captures. No data is synthesized
— the embeddings are real, the fusion is exactly api.py's pooling.

Reports, for K = 1, 3, 5:
  TAR @ FAR = 1e-3 .. 1e-6, EER, and the implied FRR at FAR = 1e-5.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Default to LFW; override with `--cache <path> --name <label>` to run
# the same fusion analysis on any embedding cache (e.g. Indian faces).
CACHE = HERE / "datasets" / "lfw" / ".embeddings_cache.npz"
REPORT = HERE / "reports" / "fusion_far.json"
if "--cache" in sys.argv:
    CACHE = Path(sys.argv[sys.argv.index("--cache") + 1])
if "--name" in sys.argv:
    REPORT = HERE / "reports" / f"fusion_far_{sys.argv[sys.argv.index('--name') + 1]}.json"

SEED = 7
N_IMPOSTOR_TARGET = 2_000_000


def fused_templates(E, by_id, K, rng):
    """For each identity with > K images: average K as the enrolment
    template (L2-normalized, exactly api.py), hold the rest as probes."""
    templates, probe_idx, probe_lab = {}, [], []
    for lab, idxs in by_id.items():
        if len(idxs) < K + 1:
            continue
        idxs = list(idxs)
        rng.shuffle(idxs)
        enroll, probe = idxs[:K], idxs[K:]
        t = E[enroll].mean(axis=0)
        t = t / (np.linalg.norm(t) + 1e-12)
        templates[lab] = t.astype(np.float32)
        for pi in probe:
            probe_idx.append(pi)
            probe_lab.append(lab)
    return templates, np.asarray(probe_idx), np.asarray(probe_lab)


def tar_at_far(gen, imp_desc, far):
    n = len(imp_desc)
    k = int(round(far * n))
    if k < 1:
        return None, None
    thr = float(imp_desc[k - 1])
    return float(np.mean(gen >= thr)), thr


def run_K(E, by_id, K):
    rng = np.random.default_rng(SEED)
    templates, probe_idx, probe_lab = fused_templates(E, by_id, K, rng)
    if not templates:
        return None
    labs = np.asarray(list(templates.keys()))
    T = np.stack([templates[l] for l in labs])           # (M, D)
    lab_to_row = {int(l): r for r, l in enumerate(labs)}
    P = E[probe_idx]                                      # (Q, D)

    # Genuine: template[lab] · probe where probe.lab == lab.
    gen = []
    for q in range(len(probe_idx)):
        lab = int(probe_lab[q])
        if lab in lab_to_row:
            gen.append(float(T[lab_to_row[lab]] @ P[q]))
    gen = np.asarray(gen)

    # Impostor: random (template, probe) with different identities.
    M, Q = len(labs), len(probe_idx)
    over = int(N_IMPOSTOR_TARGET * 2.2)
    ti = rng.integers(0, M, size=over)
    qi = rng.integers(0, Q, size=over)
    keep = labs[ti] != probe_lab[qi]
    ti, qi = ti[keep][:N_IMPOSTOR_TARGET], qi[keep][:N_IMPOSTOR_TARGET]
    imp = np.sum(T[ti] * P[qi], axis=1)
    imp_desc = np.sort(imp)[::-1]

    out = {
        "K": K,
        "n_templates": int(M),
        "n_genuine": int(len(gen)),
        "n_impostor": int(len(imp)),
        "genuine_mean": float(gen.mean()),
        "impostor_mean": float(imp.mean()),
    }
    for far in (1e-3, 1e-4, 1e-5, 1e-6):
        tar, thr = tar_at_far(gen, imp_desc, far)
        out[f"tar_at_far_{far:.0e}"] = tar
        out[f"thr_at_far_{far:.0e}"] = thr
    # FRR at the FAR=1e-5 operating point.
    t5 = out.get("tar_at_far_1e-05")
    out["frr_at_far_1e-05"] = (1.0 - t5) if t5 is not None else None
    # EER.
    grid = np.linspace(min(gen.min(), imp.min()), max(gen.max(), imp.max()), 2000)
    best = None
    for t in grid:
        far_t = float(np.mean(imp >= t))
        frr_t = float(np.mean(gen < t))
        d = abs(far_t - frr_t)
        if best is None or d < best[0]:
            best = (d, 0.5 * (far_t + frr_t))
    out["eer"] = best[1]
    return out


def main():
    if not CACHE.exists():
        raise SystemExit("run eval/run_far_sweep.py first to build the embedding cache")
    d = np.load(CACHE)
    E, L = d["E"], d["L"]
    by_id = defaultdict(list)
    for i, lab in enumerate(L):
        by_id[int(lab)].append(i)

    print("Template-fusion FAR (SDK enroll() pools K frames into one template)")
    print(f"  embeddings: {E.shape},  identities: {len(by_id)}\n")
    runs = []
    for K in (1, 3, 5):
        r = run_K(E, by_id, K)
        if r is None:
            print(f"  K={K}: no identity has > {K} images")
            continue
        runs.append(r)
        t5 = r["tar_at_far_1e-05"]
        frr5 = r["frr_at_far_1e-05"]
        print(f"  K={K}  templates={r['n_templates']:>4}  "
              f"genuine={r['n_genuine']:>6}  "
              f"TAR@1e-5={t5*100:6.2f}%  FRR@1e-5={frr5*100:5.2f}%  "
              f"EER={r['eer']*100:.3f}%")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"suite": "lfw-fusion-far", "runs": runs}, indent=2))
    print(f"\nreport -> {REPORT}")


if __name__ == "__main__":
    main()
