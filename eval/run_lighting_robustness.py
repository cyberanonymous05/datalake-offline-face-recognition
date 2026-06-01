#!/usr/bin/env python3
"""
Lighting-robustness benchmark — does the SDK recognize faces under the
outdoor conditions NHAI actually deploys in (harsh sun, low light, hard
shadow, glare), and does env_preproc recover the loss?

Protocol (real LFW images, identical detect->align->embed->cosine):
  * pick identities with >=2 images: img[0] = clean enrolment reference,
    img[1] = probe.
  * degrade each probe with a photometric model of each condition.
  * embed the probe BOTH ways: raw, and after env_preproc on the aligned
    crop (the v1.2 path).
  * report, per condition: detection rate, genuine-pair mean cosine, and
    balanced verification accuracy WITHOUT vs WITH env_preproc.

Degradations are standard photometric augmentations (brightness/gamma
scaling, gradient shadow, specular blobs) — not new faces.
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
from datalake_face.env_preproc import preprocess_frame  # noqa: E402
from datalake_face.geometry import align_arcface  # noqa: E402
from datalake_face.recognizer import load_recognizer  # noqa: E402

LFW = HERE / "datasets" / "lfw" / "lfw-deepfunneled"
REPORT = HERE / "reports" / "lighting_robustness.json"
N_IDENTITIES = 400          # keeps the run under the process time budget
SEED = 3


# ── photometric degradation models ─────────────────────────────────────

def deg_clean(img):
    return img


def deg_sunlight(img):
    # harsh sun / overexposure: lift + gain, clip highlights.
    out = img.astype(np.float32) * 1.75 + 30.0
    return np.clip(out, 0, 255).astype(np.uint8)


def deg_lowlight(img):
    # dusk / shade: crush to ~1/3 brightness + sensor noise.
    rng = np.random.default_rng(SEED)
    out = img.astype(np.float32) * 0.32 + rng.normal(0, 6, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def deg_shadow(img):
    # side-lit hard shadow: left edge ~0.3, right edge full brightness.
    h, w = img.shape[:2]
    grad = np.linspace(0.30, 1.0, w, dtype=np.float32)
    out = img.astype(np.float32) * np.tile(grad, (h, 1))[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def deg_glare(img):
    # sweat / sun specular blobs.
    h, w = img.shape[:2]
    rng = np.random.default_rng(SEED)
    out = img.astype(np.float32).copy()
    yy, xx = np.ogrid[:h, :w]
    for _ in range(3):
        cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
        r = int(rng.integers(8, 18))
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * r * r))
        out += blob[..., None] * 220.0
    return np.clip(out, 0, 255).astype(np.uint8)


CONDITIONS = {
    "clean": deg_clean, "sunlight": deg_sunlight,
    "lowlight": deg_lowlight, "shadow": deg_shadow, "glare": deg_glare,
}


def balanced_acc(gen: np.ndarray, imp: np.ndarray) -> float:
    lo, hi = min(gen.min(), imp.min()), max(gen.max(), imp.max())
    return float(max(0.5 * np.mean(gen >= t) + 0.5 * np.mean(imp < t)
                     for t in np.linspace(lo, hi, 400)))


def main():
    det = FaceDetector(model_dir=str(ROOT / "models"), allow_download=False)
    rec = load_recognizer(str(ROOT / "models"))
    if getattr(rec, "is_fallback", False):
        raise SystemExit("real recognizer required")

    # pick identities with >=2 images
    rng = np.random.default_rng(SEED)
    ids = [d for d in sorted(LFW.iterdir()) if d.is_dir()
           and len(list(d.glob("*.jpg"))) >= 2]
    rng.shuffle(ids)
    ids = ids[:N_IDENTITIES]

    def embed_bgr(img):
        d = det.detect_largest(img)
        if d is None:
            return None
        return rec.embed(align_arcface(img, d.landmarks)), d

    def embed_with_preproc(img):
        d = det.detect_largest(img)
        if d is None:
            return None
        aligned = align_arcface(img, d.landmarks)
        pre, _ = preprocess_frame(aligned)
        return rec.embed(pre)

    # clean references (img[0])
    refs, probe_paths = [], []
    for d in ids:
        imgs = sorted(d.glob("*.jpg"))
        rimg = cv2.imread(str(imgs[0]))
        r = embed_bgr(rimg)
        if r is None:
            continue
        refs.append(r[0])
        probe_paths.append(str(imgs[1]))
    R = np.stack(refs)
    print(f"references: {len(R)}  (identities with detectable img[0])", flush=True)

    t0 = time.time()
    results = {}
    for cond, fn in CONDITIONS.items():
        det_hits = 0
        # probe embeddings, raw and preprocessed
        emb_raw, emb_pre, keep = [], [], []
        for i, p in enumerate(probe_paths):
            img = cv2.imread(p)
            dimg = fn(img)
            r = embed_bgr(dimg)
            if r is None:
                continue
            det_hits += 1
            emb_raw.append(r[0])
            emb_pre.append(embed_with_preproc(dimg))
            keep.append(i)
        keep = np.asarray(keep)
        Rk = R[keep]
        for label, P in (("raw", np.stack(emb_raw)), ("preproc", np.stack(emb_pre))):
            S = Rk @ P.T                       # (n,n) ref-vs-probe cosine
            gen = np.diag(S)
            imp = S[~np.eye(len(S), dtype=bool)]
            results.setdefault(cond, {})[label] = {
                "genuine_mean": float(gen.mean()),
                "balanced_acc": balanced_acc(gen, imp),
            }
        results[cond]["detect_rate"] = det_hits / len(probe_paths)
        r = results[cond]
        print(f"  {cond:9s} detect={r['detect_rate']*100:5.1f}%  "
              f"genuine raw={r['raw']['genuine_mean']:.3f}->pre={r['preproc']['genuine_mean']:.3f}  "
              f"bal-acc raw={r['raw']['balanced_acc']*100:5.2f}% -> "
              f"pre={r['preproc']['balanced_acc']*100:5.2f}%", flush=True)

    print(f"\n({time.time()-t0:.0f}s)")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"suite": "lighting-robustness",
                                  "n_refs": len(R), "results": results}, indent=2))
    print(f"report -> {REPORT}")


if __name__ == "__main__":
    main()
