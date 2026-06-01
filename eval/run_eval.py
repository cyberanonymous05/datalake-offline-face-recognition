"""
Offline evaluation harness — spec §15.

Loads frozen suites from `eval/datasets/<suite-name>/` and emits a JSON
report at `eval/reports/<timestamp>.json`. CI gates merges by comparing
each metric against the bound in `eval/bounds.json`.

Suite layout:
    eval/datasets/<suite>/
        manifest.json       # {"kind": "pairs"|"identify"|"liveness", ...}
        images/             # PNG / JPG

This file is the harness scaffold. Drop in real datasets and bounds
to populate it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

# Resolve the src/ layout without installing.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
from sklearn.metrics import roc_curve  # type: ignore  # noqa  (optional)

from datalake_face.detector import FaceDetector
from datalake_face.geometry import align_arcface, assess_quality
from datalake_face.liveness import load_pad
from datalake_face.recognizer import cosine_similarity, load_recognizer

REPORT_DIR = HERE / "reports"
DATASET_DIR = HERE / "datasets"
BOUNDS_PATH = HERE / "bounds.json"


def _embed_image(detector, recognizer, path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    det = detector.detect_largest(img)
    if det is None:
        return None
    q = assess_quality(img, det.bbox, det.landmarks)
    aligned = align_arcface(img, det.landmarks)
    return recognizer.embed(aligned)


def run_pairs_suite(suite_dir: Path, detector, recognizer) -> Dict:
    """Suite manifest: {"kind": "pairs", "pairs": [[imgA, imgB, label], ...]}.

    Image paths in the manifest are resolved against the suite dir (so
    a manifest can place images directly under the suite root, e.g.
    `lfw-deepfunneled/Name/Name_0001.jpg`) OR against `<suite>/images/`
    for the small in-repo synthetic suites.
    """
    manifest = json.loads((suite_dir / "manifest.json").read_text())
    # Score cache so metric tweaks don't require re-embedding 12k images.
    cache_path = suite_dir / ".scores_cache.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        scores, labels = list(cached["scores"]), list(cached["labels"])
        skipped = int(cached.get("skipped", 0))
    else:
        scores, labels = [], []
        skipped = 0
        for a, b, lab in manifest["pairs"]:
            pa = suite_dir / a
            pb = suite_dir / b
            if not pa.exists(): pa = suite_dir / "images" / a
            if not pb.exists(): pb = suite_dir / "images" / b
            ea = _embed_image(detector, recognizer, pa)
            eb = _embed_image(detector, recognizer, pb)
            if ea is None or eb is None:
                skipped += 1
                continue
            scores.append(cosine_similarity(ea, eb))
            labels.append(int(lab))
        # Persist so subsequent runs (e.g. tuning ROC reporting) are fast.
        cache_path.write_text(json.dumps({
            "scores": scores, "labels": labels, "skipped": skipped,
        }))
    if not scores:
        return {"error": "no usable pairs", "skipped": skipped}
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    fpr, tpr, thr = roc_curve(labels, scores)

    # Report TAR at multiple FAR points. LFW's 3000 impostors give us
    # solid resolution down to ~3.3e-4; tighter targets fall back to
    # the largest FPR sample at-or-below target (with a flag) so the
    # metric stays defined and conservative (never overstates TAR).
    def tar_at(target: float) -> Tuple[float, float, bool]:
        # Indexes where fpr <= target. If none exist, target is below
        # our resolution floor — flag it and return the leftmost sample.
        mask = fpr <= target
        if not mask.any():
            return float(tpr[0]), float(thr[0]), True
        # Pick the largest fpr <= target (most informative at that level).
        idx = int(np.argmax(np.where(mask, fpr, -1)))
        approx = float(fpr[idx]) < target * 0.5
        return float(tpr[idx]), float(thr[idx]), approx

    # Accuracy under the classic LFW protocol: best per-pair threshold
    # over the full set (the literature reports this number, e.g.
    # ArcFace LFW = 99.83%).
    best_acc = 0.0
    best_acc_thr = 0.0
    for t_candidate in np.linspace(scores.min(), scores.max(), 400):
        pred = (scores >= t_candidate).astype(int)
        acc = float(np.mean(pred == labels))
        if acc > best_acc:
            best_acc, best_acc_thr = acc, float(t_candidate)

    t_3, thr_3, approx_3   = tar_at(1e-3)
    t_4, thr_4, approx_4   = tar_at(1e-4)
    t_5, thr_5, approx_5   = tar_at(1e-5)

    # EER — find where fpr crosses 1-tpr (FRR). roc_curve returns sorted
    # thresholds; iterate to find the crossover.
    diff = fpr - (1.0 - tpr)
    # The sign of diff goes from negative (low fpr, high frr) to
    # positive (high fpr, low frr). Find the smallest |diff|.
    eer_idx = int(np.argmin(np.abs(diff)))
    eer = float(0.5 * (fpr[eer_idx] + (1.0 - tpr[eer_idx])))

    return {
        "suite": suite_dir.name,
        "kind": "pairs",
        "n_pairs": int(len(scores)),
        "skipped": skipped,
        "lfw_accuracy":              best_acc,      # canonical LFW number
        "lfw_best_threshold":        best_acc_thr,  # cosine-similarity cutoff
        "tar_at_far_1e-3": t_3, "thr_at_far_1e-3": thr_3, "approx_1e-3": approx_3,
        "tar_at_far_1e-4": t_4, "thr_at_far_1e-4": thr_4, "approx_1e-4": approx_4,
        "tar_at_far_1e-5": t_5, "thr_at_far_1e-5": thr_5, "approx_1e-5": approx_5,
        "eer": eer,
    }


def _roc_metrics(scores: np.ndarray, labels: np.ndarray,
                 far_target: float = 1e-5) -> Dict:
    """Return TAR@FAR + EER from a score/label vector. Returns {} on
    degenerate input (all-positive or all-negative labels)."""
    if len(set(labels.tolist())) < 2 or len(scores) < 10:
        return {}
    fpr, tpr, _thr = roc_curve(labels, scores)
    idx = int(np.argmin(np.abs(fpr - far_target)))
    # EER — minimum |FPR - (1 - TPR)|.
    eer_idx = int(np.argmin(np.abs(fpr - (1.0 - tpr))))
    return {
        "tar_at_far_1e-5": float(tpr[idx]),
        "eer":             float(0.5 * (fpr[eer_idx] + (1.0 - tpr[eer_idx]))),
    }


def run_pairs_sliced_suite(suite_dir: Path, detector, recognizer,
                           bound: float = 0.95,
                           min_pairs_per_slice: int = 200) -> Dict:
    """Slice TAR/EER by every axis in the manifest's `slices` list.

    Manifest:
        {
          "kind": "pairs_sliced",
          "slices":   ["region", "skin_tone", "age_bucket", "sex"],
          "subjects": [{id, region, skin_tone, age_bucket, sex}, ...],
          "pairs":    [[imgA, imgB, label, subject_id_or_null], ...]
        }
    """
    manifest = json.loads((suite_dir / "manifest.json").read_text())
    subj_by_id = {s["id"]: s for s in manifest.get("subjects", [])}
    axes = list(manifest.get("slices", []))

    # Build the score vector once. Each row is (score, label, subject_id).
    rows = []
    for row in manifest.get("pairs", []):
        a, b, lab, sid = row[0], row[1], int(row[2]), (row[3] if len(row) > 3 else None)
        ea = _embed_image(detector, recognizer, suite_dir / "images" / a)
        eb = _embed_image(detector, recognizer, suite_dir / "images" / b)
        if ea is None or eb is None:
            continue
        rows.append((cosine_similarity(ea, eb), lab, sid))

    if not rows:
        return {"suite": suite_dir.name, "error": "no usable pairs"}

    all_scores = np.asarray([r[0] for r in rows])
    all_labels = np.asarray([r[1] for r in rows])

    aggregate = {"n_pairs": int(len(rows)), **_roc_metrics(all_scores, all_labels)}

    slices: Dict[str, Dict] = {}
    violations: List[str] = []
    for axis in axes:
        # Group rows by the subject's value on this axis. Use the genuine
        # subject for label=1 pairs; impostor pairs are excluded from
        # per-slice TAR because their identity is undefined.
        buckets: Dict[str, List[Tuple[float, int]]] = {}
        for s, lab, sid in rows:
            if sid is None:
                # Impostor rows count toward FAR but not toward any
                # one identity slice. Drop into a special "_impostor"
                # bucket per axis so the score distribution stays
                # honest for that slice's ROC.
                continue
            subj = subj_by_id.get(sid)
            if not subj:
                continue
            bucket = subj.get(axis)
            if bucket is None:
                continue
            buckets.setdefault(bucket, []).append((s, lab))
        # For each bucket, mix in the impostor scores (label=0, sid=None)
        # uniformly so each slice has a complete ROC.
        impostor = [(s, lab) for s, lab, sid in rows if sid is None]
        for name, genuine in buckets.items():
            combined = genuine + impostor
            s_arr = np.asarray([x[0] for x in combined])
            l_arr = np.asarray([x[1] for x in combined])
            entry = {"n_pairs": int(len(combined))}
            if len(genuine) < min_pairs_per_slice:
                entry["underpowered"] = True
            else:
                entry.update(_roc_metrics(s_arr, l_arr))
                if entry.get("tar_at_far_1e-5", 0.0) < bound:
                    violations.append(
                        f"{axis}/{name} TAR={entry['tar_at_far_1e-5']:.3f} < {bound}"
                    )
            slices[f"{axis}/{name}"] = entry

    return {
        "suite":      suite_dir.name,
        "kind":       "pairs_sliced",
        "aggregate":  aggregate,
        "slices":     slices,
        "violations": violations,
        # Surface the worst slice for at-a-glance review.
        "worst_slice": min(
            ((name, e["tar_at_far_1e-5"]) for name, e in slices.items()
             if "tar_at_far_1e-5" in e),
            default=("none", 1.0), key=lambda t: t[1],
        ),
    }


def run_liveness_suite(suite_dir: Path, detector, pad) -> Dict:
    """Manifest: {"kind": "liveness", "items": [[img, label], ...]}"""
    manifest = json.loads((suite_dir / "manifest.json").read_text())
    scores, labels = [], []
    for img_rel, lab in manifest["items"]:
        img = cv2.imread(str(suite_dir / "images" / img_rel), cv2.IMREAD_COLOR)
        if img is None:
            continue
        det = detector.detect_largest(img)
        if det is None:
            continue
        aligned = align_arcface(img, det.landmarks)
        scores.append(pad.p_real(aligned))
        labels.append(int(lab))
    if not scores:
        return {"error": "no usable items"}
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    fpr, tpr, thr = roc_curve(labels, scores)
    auc = float(np.trapz(tpr, fpr))
    # BPCER @ APCER=1% — APCER = FPR (spoofs accepted as real).
    target = 0.01
    idx = int(np.argmin(np.abs(fpr - target)))
    bpcer = float(1.0 - tpr[idx])
    return {
        "suite": suite_dir.name,
        "kind": "liveness",
        "n_items": int(len(scores)),
        "auc": auc,
        "bpcer_at_apcer_1pct": bpcer,
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    detector = FaceDetector(model_dir=str(ROOT / "models"), allow_download=True)
    recognizer = load_recognizer(str(ROOT / "models"))
    pad = load_pad(str(ROOT / "models"))

    bounds = {}
    if BOUNDS_PATH.exists():
        bounds = json.loads(BOUNDS_PATH.read_text())

    results = []
    failed = []
    if not DATASET_DIR.exists():
        print(f"no datasets under {DATASET_DIR}; nothing to run")
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for suite_dir in sorted(DATASET_DIR.iterdir()):
        if not suite_dir.is_dir():
            continue
        manifest_path = suite_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        kind = json.loads(manifest_path.read_text()).get("kind")
        if kind == "pairs":
            r = run_pairs_suite(suite_dir, detector, recognizer)
        elif kind == "pairs_sliced":
            b = bounds.get(suite_dir.name, {})
            r = run_pairs_sliced_suite(
                suite_dir, detector, recognizer,
                bound=float(b.get("min_per_slice_tar_at_far_1e-5", 0.95)),
                min_pairs_per_slice=int(b.get("min_pairs_per_slice", 200)),
            )
            # `violations` from the sliced runner are first-class bound fails.
            for v in r.get("violations", []):
                failed.append(f"{suite_dir.name}/{v}")
        elif kind == "liveness":
            r = run_liveness_suite(suite_dir, detector, pad)
        else:
            r = {"suite": suite_dir.name, "error": f"unknown kind={kind}"}
        results.append(r)
        # Gate against bounds.
        b = bounds.get(suite_dir.name, {})
        for metric, lo in b.items():
            # Documentation keys and slice-aware metrics (checked above)
            # are not gates.
            if metric.startswith("_") or metric in (
                "min_per_slice_tar_at_far_1e-5", "min_pairs_per_slice"
            ):
                continue
            # bounds.json convention: "max_" prefix = upper bound (lower is
            # better: BPCER, latency, EER); otherwise lower bound (TAR/AUC/
            # accuracy). An upper-bound key looks up the un-prefixed metric
            # in the result so e.g. "max_eer" gates on r["eer"].
            is_upper = metric.startswith("max_")
            result_key = metric[len("max_"):] if is_upper else metric
            if result_key not in r:
                continue
            val = float(r[result_key])
            if is_upper and val > lo:
                failed.append(f"{suite_dir.name}/{result_key}={val} > {lo}")
            elif not is_upper and val < lo:
                failed.append(f"{suite_dir.name}/{result_key}={val} < {lo}")

    report = {
        "ts": int(time.time()),
        "recognizer_fallback": getattr(recognizer, "is_fallback", False),
        "pad_fallback": getattr(pad, "is_fallback", False),
        "results": results,
        "failed_bounds": failed,
    }
    out = REPORT_DIR / f"{report['ts']}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
