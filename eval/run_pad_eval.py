#!/usr/bin/env python3
"""
Controlled PAD (presentation-attack-detection / anti-spoof) evaluation —
criterion-1 liveness number.

HEADLINE — the ACTIVE GEOMETRIC CHALLENGE (deliverable 1a):
  The meaningful, measured offline anti-spoof is the active challenge: a
  static repeated-frame "photo"/screen sequence produces ~0 motion and is
  rejected by the geometric gate (measured static_photo_rejection_rate).
  That is what headlines the report. Live-accept is CONDITIONAL on the user
  performing the prompted gesture (a threshold on measured motion), so it is
  not measurable on LFW still portraits and is kept only as an internal
  diagnostic, never a headline metric.

THE PASSIVE 2D PAD IS A FALLBACK (and is reported honestly as weak):
  This is a CONTROLLED SIMULATION, not a real spoof-capture benchmark.
  There is no real spoof dataset or PAD weights on disk, so the heuristic
  2D PAD that ships when weights are absent (Heuristic2DPAD) is a FALLBACK,
  measured against SYNTHETIC print/replay attacks (eval/pad_attacks.py,
  Task 5). The attacks model the dominant artifacts of paper-print and
  screen-replay recapture (lost high-frequency texture, JPEG blockiness,
  moiré / screen-door grid, specular band, gamma shift) — they are NOT field
  spoof capture. The fallback's AUC/EER/APCER are weak (below chance on
  replay); they are reported under passive_2d_pad_fallback and clearly
  labeled the fallback, NOT the system's headline anti-spoof.

  A real PASSIVE PAD number requires CelebA-Spoof + MiniFASNet weights
  (scripts/fetch_models.sh); production loads those (gated by the
  celeba-spoof-mini / nhai-pad-field bounds). Hence the report carries
  protocol "controlled-simulation", a limitations string, and the fallback's
  is_fallback flag so no one mistakes the heuristic for a field PAD benchmark.

PROTOCOL (so drift is well defined):
  1. Bona-fide set: a bounded, deterministic LFW subset (<= ~600 images).
     identities sorted by name; for each image detect_largest + ArcFace-align
     -> a 112x112 bona-fide crop (skip images with no detected face). The
     identity label is remembered alongside each crop.
  2. ACTIVE CHALLENGE (headline): LFW identities with >= 5 images. For each
     sampled id a "live" sequence = the Detections from detect_largest on 5 of
     that id's images (real pose / expression variation -> yaw + blink delta),
     and a "photo" sequence = ONE Detection repeated 5x (zero motion). Run
     evaluate_active_pad on each; report static_photo_rejection_rate
     (= 1 - photo_pass_rate). live_pass_rate is kept only as an internal
     diagnostic (LFW stills are not gesture sequences).
  3. Passive 2D PAD FALLBACK scoring: for each bona-fide aligned crop also
     build a print and a replay attack OF THE ALIGNED CROP. Score
     Heuristic2DPAD().p_real on the bona-fide crop and on each attack. Per
     attack type AND combined (print+replay pooled) compute:
       - AUC  = P(p_real(bonafide) > p_real(attack)), via the rank/U-statistic
       - EER  between bona-fide (positive) and attack (negative) p_real dists
       - APCER@BPCER=1% = fraction of attacks ACCEPTED (p_real >= tau) at the
         threshold tau where ~1% of bona-fide are REJECTED (p_real < tau).

Run:  DLF_NO_MEM_ARENA=1 python3 eval/run_pad_eval.py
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
# src/ for the datalake_face package; ROOT so `eval` is importable as a
# package (pad_attacks lives in eval/). ROOT is required when this file is run
# as a direct script — Python then puts eval/ (not the cwd) on sys.path, so
# `import eval.*` would otherwise fail.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from datalake_face.detector import FaceDetector  # noqa: E402
from datalake_face.geometry import align_arcface  # noqa: E402
from datalake_face.liveness import Heuristic2DPAD, evaluate_active_pad  # noqa: E402

from eval.pad_attacks import make_print_attack, make_replay_attack  # noqa: E402

LFW_DIR = HERE / "datasets" / "lfw" / "lfw-deepfunneled"
REPORT = HERE / "reports" / "pad_eval.json"
BOUNDS = HERE / "bounds.json"

# Bounded, deterministic subset budgets (keep wall time < ~110s).
MAX_BONAFIDE = 600          # cap bona-fide aligned crops (spec: <= ~600)
ACTIVE_MAX_IDENTITIES = 40  # identities sampled for the active challenge
ACTIVE_SEQ_LEN = 5          # frames per active sequence (>= 5 required)
LIMITATIONS = (
    "Controlled print/replay simulation on the FALLBACK heuristic; not field "
    "spoof capture. The measured active-challenge static-photo rejection is "
    "the deliverable-1a anti-spoof. A real passive-PAD number needs MiniFASNet "
    "weights (scripts/fetch_models.sh)."
)


# ---------------------------------------------------------------------------
# Metric helpers (unit-tested in tests/test_pad_eval.py).
#
# Convention: p_real is HIGHER for genuine / bona-fide faces. So bona-fide is
# the POSITIVE class and attacks are the NEGATIVE class. A sample is ACCEPTED
# (classified as real) when p_real >= tau.
# ---------------------------------------------------------------------------
def auc_score(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC = P(score(pos) > score(neg)), ties counted as 0.5.

    Computed via the Mann-Whitney U / rank statistic on the pooled scores,
    not the O(n^2) double loop:
        AUC = (R_pos - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    where R_pos is the sum of (average) ranks of the positive samples in the
    pooled, ascending-sorted score array. Average ranks handle ties so that
    pos == neg contributes exactly 0.5 (consistent with the definition above).
    """
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    allscores = np.concatenate([pos, neg])
    order = np.argsort(allscores, kind="mergesort")
    ranks = np.empty(len(allscores), dtype=np.float64)
    sorted_scores = allscores[order]
    # Assign average ranks (1-based) to tied groups.
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # mean of (i+1 .. j+1)
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    r_pos = float(ranks[:n_pos].sum())
    auc = (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def eer_score(pos: np.ndarray, neg: np.ndarray, grid_points: int = 2000) -> float:
    """Equal error rate between bona-fide (pos) and attack (neg) p_real dists.

    Accept when p_real >= tau. As tau rises:
      - APCER(tau) = P(attack accepted)   = mean(neg >= tau)   (false accept)
      - BPCER(tau) = P(bona-fide rejected) = mean(pos <  tau)   (false reject)
    Scan tau over the pooled score range, return 0.5*(APCER+BPCER) at the tau
    minimising |APCER - BPCER|.
    """
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    lo = min(pos.min(), neg.min())
    hi = max(pos.max(), neg.max())
    best = None
    for tau in np.linspace(lo, hi, grid_points):
        apcer = float(np.mean(neg >= tau))
        bpcer = float(np.mean(pos < tau))
        d = abs(apcer - bpcer)
        if best is None or d < best[0]:
            best = (d, 0.5 * (apcer + bpcer))
    return float(best[1])


def apcer_at_bpcer(pos: np.ndarray, neg: np.ndarray,
                   bpcer_target: float = 0.01) -> float:
    """APCER (fraction of attacks ACCEPTED) at the operating point where
    BPCER ~= `bpcer_target` (fraction of bona-fide REJECTED).

    Accept when p_real >= tau. BPCER(tau) = mean(pos < tau) is non-decreasing
    in tau. Pick the smallest tau whose BPCER >= bpcer_target (i.e. reject the
    lowest-scoring ~target fraction of bona-fide), then report the attack
    accept rate APCER(tau) = mean(neg >= tau) at that tau.
    """
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # tau = the bpcer_target-quantile of bona-fide scores. Rejecting pos < tau
    # rejects ~bpcer_target of bona-fide. np.quantile(..., 'lower') keeps the
    # realised BPCER as close to (and not wildly above) the target as the
    # discrete sample allows.
    tau = float(np.quantile(pos, bpcer_target, method="lower"))
    apcer = float(np.mean(neg >= tau))
    return apcer


def twod_block(bonafide: np.ndarray, attack: np.ndarray) -> dict:
    """All three 2D-PAD metrics for one (bona-fide vs attack) score pairing."""
    return {
        "auc": round(auc_score(bonafide, attack), 4),
        "eer": round(eer_score(bonafide, attack), 4),
        "apcer_at_bpcer_1pct": round(apcer_at_bpcer(bonafide, attack, 0.01), 4),
    }


# ---------------------------------------------------------------------------
# Bona-fide subset: detect + ArcFace-align a bounded LFW slice.
# ---------------------------------------------------------------------------
def select_bonafide_images(max_images: int = MAX_BONAFIDE):
    """Deterministic list of (image_path, identity_label) for the bona-fide
    set. Identities sorted by name; walk in order until max_images reached."""
    ids = sorted([d for d in LFW_DIR.iterdir() if d.is_dir()])
    selected = []
    label = 0
    for d in ids:
        files = sorted(d.glob("*.jpg"))
        if not files:
            continue
        took = False
        for f in files:
            if len(selected) >= max_images:
                break
            selected.append((f, label, d.name))
            took = True
        if took:
            label += 1
        if len(selected) >= max_images:
            break
    return selected


def build_bonafide_crops(detector: FaceDetector, selected):
    """Detect + align each selected image ONCE. Returns (crops, id_names).

    crops:    list of 112x112 BGR uint8 aligned bona-fide crops.
    id_names: parallel list of identity directory names (which identity each
              crop came from). Images with no detected face are skipped.
    """
    crops, id_names = [], []
    skip = 0
    t0 = time.perf_counter()
    for path, _label, id_name in selected:
        img = cv2.imread(str(path))
        if img is None:
            skip += 1
            continue
        det = detector.detect_largest(img)
        if det is None:
            skip += 1
            continue
        crops.append(align_arcface(img, det.landmarks))
        id_names.append(id_name)
    print(f"bona-fide: {len(crops)} aligned crops "
          f"({skip} skipped, no face) in {time.perf_counter()-t0:.1f}s",
          flush=True)
    return crops, id_names


# ---------------------------------------------------------------------------
# Active challenge: real multi-frame sequences vs a single repeated frame.
# ---------------------------------------------------------------------------
def select_active_identities(max_identities: int = ACTIVE_MAX_IDENTITIES,
                             seq_len: int = ACTIVE_SEQ_LEN):
    """Deterministic list of (id_name, [image_paths]) for identities with at
    least `seq_len` images (sorted by name, capped)."""
    ids = sorted([d for d in LFW_DIR.iterdir() if d.is_dir()])
    out = []
    for d in ids:
        if len(out) >= max_identities:
            break
        files = sorted(d.glob("*.jpg"))
        if len(files) < seq_len:
            continue
        out.append((d.name, files[:seq_len]))
    return out


def run_active_challenge(detector: FaceDetector, identities, seq_len: int):
    """For each identity build a 'live' (5 distinct frames -> motion) and a
    'photo' (1 frame x5 -> static) Detection sequence, run evaluate_active_pad
    on each. Returns (n_used, live_pass_rate, photo_pass_rate)."""
    live_pass, photo_pass, n_used = 0, 0, 0
    for id_name, paths in identities:
        dets = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            det = detector.detect_largest(img)
            if det is not None:
                dets.append(det)
        if len(dets) < seq_len:
            # Need a full live sequence to make a fair live-vs-photo comparison.
            continue
        n_used += 1
        live_seq = dets[:seq_len]
        photo_seq = [dets[0]] * seq_len  # one frame repeated -> zero motion
        live_rep = evaluate_active_pad(live_seq)
        photo_rep = evaluate_active_pad(photo_seq)
        live_pass += int(live_rep.passed)
        photo_pass += int(photo_rep.passed)
    if n_used == 0:
        return 0, float("nan"), float("nan")
    return n_used, live_pass / n_used, photo_pass / n_used


def main():
    if not LFW_DIR.exists():
        raise SystemExit(f"LFW not found at {LFW_DIR}")

    t_start = time.perf_counter()
    pad = Heuristic2DPAD()
    print(f"PAD: Heuristic2DPAD (is_fallback={pad.is_fallback})", flush=True)

    detector = FaceDetector(model_dir=str(ROOT / "models"), allow_download=False)

    # ---- 1. bona-fide crops ------------------------------------------------
    selected = select_bonafide_images(MAX_BONAFIDE)
    print(f"bona-fide subset: {len(selected)} candidate images (pre-detect)",
          flush=True)
    crops, _id_names = build_bonafide_crops(detector, selected)
    if len(crops) < 8:
        raise SystemExit("too few aligned bona-fide crops; aborting")

    # ---- 2. 2D PAD scoring -------------------------------------------------
    t0 = time.perf_counter()
    s_bonafide, s_print, s_replay = [], [], []
    for crop in crops:
        s_bonafide.append(pad.p_real(crop))
        s_print.append(pad.p_real(make_print_attack(crop)))
        s_replay.append(pad.p_real(make_replay_attack(crop)))
    s_bonafide = np.asarray(s_bonafide, dtype=np.float64)
    s_print = np.asarray(s_print, dtype=np.float64)
    s_replay = np.asarray(s_replay, dtype=np.float64)
    s_combined = np.concatenate([s_print, s_replay])
    print(f"2D scoring: {len(crops)} bona-fide + "
          f"{len(s_print)} print + {len(s_replay)} replay "
          f"in {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"  mean p_real: bonafide={s_bonafide.mean():.3f} "
          f"print={s_print.mean():.3f} replay={s_replay.mean():.3f}",
          flush=True)

    twod = {
        "print": twod_block(s_bonafide, s_print),
        "replay": twod_block(s_bonafide, s_replay),
        "combined": twod_block(s_bonafide, s_combined),
    }
    print("  FALLBACK heuristic (production uses MiniFASNet) — weak vs "
          "synthetic attacks:", flush=True)
    for k, v in twod.items():
        print(f"    {k:8s}: AUC={v['auc']:.4f}  EER={v['eer']:.4f}  "
              f"APCER@BPCER1%={v['apcer_at_bpcer_1pct']:.4f}", flush=True)

    # ---- 3. active challenge ----------------------------------------------
    # The MEANINGFUL, measured anti-spoof (deliverable 1a): a static photo /
    # screen produces ~0 motion and is rejected by the geometric gate. The
    # live-accept rate is a conditional diagnostic only (LFW still portraits
    # are not gesture sequences), so it is NOT a headline metric.
    t0 = time.perf_counter()
    identities = select_active_identities(ACTIVE_MAX_IDENTITIES, ACTIVE_SEQ_LEN)
    n_ids, live_rate, photo_rate = run_active_challenge(
        detector, identities, ACTIVE_SEQ_LEN
    )
    static_photo_rejection = round(1.0 - photo_rate, 4)
    print(f"active: {n_ids} identities (>= {ACTIVE_SEQ_LEN} frames) "
          f"in {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- report ------------------------------------------------------------
    report = {
        "suite": "pad-controlled-sim",
        "protocol": "controlled-simulation",
        "headline": "active-geometric-challenge",
        "active_challenge": {
            "static_photo_rejection_rate": static_photo_rejection,
            "n_photo_sequences": int(n_ids),
            "note": (
                "Primary offline anti-spoof (deliverable 1a: blink/turn/"
                "smile). Gates on measured yaw_delta>=12deg + blink; a static "
                "photo/screen produces ~0 motion and is rejected. Live-accept "
                "is conditional on the user performing the prompted gesture (a "
                "threshold on measured motion), so it is not measurable on LFW "
                "still portraits."
            ),
            # Internal diagnostic only (NOT a headline metric): LFW still
            # portraits are not gesture sequences, so this is not a real
            # live-accept rate.
            "_diag_live_pass_rate": round(live_rate, 4),
        },
        "passive_2d_pad_fallback": {
            "is_fallback": bool(pad.is_fallback),
            "note": (
                "FALLBACK texture heuristic, used only when trained MiniFASNet "
                "weights are absent. Weak against adversarial synthetic "
                "attacks (below) — this is why production loads MiniFASNet "
                "(scripts/fetch_models.sh; gated by the celeba-spoof-mini / "
                "nhai-pad-field bounds). NOT the system's headline anti-spoof."
            ),
            "n_bonafide": int(len(crops)),
            "print": twod["print"],
            "replay": twod["replay"],
            "combined": twod["combined"],
        },
        "limitations": LIMITATIONS,
    }
    print("\nHEADLINE — active geometric challenge (deliverable 1a):", flush=True)
    print(f"  static_photo_rejection_rate = {static_photo_rejection:.4f} "
          f"(over {n_ids} repeated-frame photo sequences)", flush=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {REPORT}", flush=True)

    # ---- bounds gate (gate the MEANINGFUL property, not the weak fallback) --
    # The active challenge must reject 100% of static-photo sequences. We do
    # NOT gate the below-chance fallback AUC as if it were good.
    update_bounds_gate(static_photo_rejection)
    print(f"bounds: pad-controlled-sim.min_static_photo_rejection = 1.0 "
          f"(measured static-photo rejection = {static_photo_rejection})",
          flush=True)

    print(f"total wall time: {time.perf_counter()-t_start:.1f}s", flush=True)


def update_bounds_gate(static_photo_rejection: float) -> None:
    """Insert/refresh the pad-controlled-sim bounds entry, gating the
    MEANINGFUL property: the active challenge must reject 100% of static-photo
    sequences (min_static_photo_rejection = 1.0). We do NOT gate the
    below-chance fallback AUC as if it were good.

    Preserves the rest of bounds.json (and its hand-formatted, one-entry-per-
    line style) verbatim via a surgical text edit rather than a full
    reserialization. Idempotent: re-running replaces the line in place.
    Asserts the measured rejection actually meets the 1.0 gate before writing."""
    import re

    assert static_photo_rejection >= 1.0, (
        f"active challenge must reject 100% of static-photo sequences; "
        f"measured {static_photo_rejection}"
    )
    text = BOUNDS.read_text()
    entry = '  "pad-controlled-sim": { "min_static_photo_rejection": 1.0 }'

    # Validate the result parses before writing.
    line_re = re.compile(r'^[ \t]*"pad-controlled-sim":.*$\n?', re.MULTILINE)
    if line_re.search(text):
        new_text = line_re.sub(entry + "\n", text, count=1)
    else:
        # Insert before the closing brace, appending a comma to the prior line.
        lines = text.rstrip().splitlines()
        assert lines[-1].strip() == "}", "unexpected bounds.json shape"
        if not lines[-2].rstrip().endswith(","):
            lines[-2] = lines[-2].rstrip() + ","
        lines.insert(len(lines) - 1, entry)
        new_text = "\n".join(lines) + "\n"

    parsed = json.loads(new_text)  # raises if we corrupted the JSON
    assert parsed["pad-controlled-sim"]["min_static_photo_rejection"] == 1.0
    BOUNDS.write_text(new_text)


if __name__ == "__main__":
    main()
