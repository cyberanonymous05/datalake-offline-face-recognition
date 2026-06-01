#!/usr/bin/env python3
"""
End-to-end recognition demo on real faces — runnable on any laptop, no
phone or RN toolchain needed.

Flow:
  1. Load the shipped FP16 recognizer + YuNet detector.
  2. Enrol three people from a few LFW photos each (pooled template —
     exactly what api.enroll() does, minus the live blink/turn gate,
     which static photos can't satisfy by design).
  3. Identify a held-out photo of person #1 against the 3-person gallery.
  4. Print the ranked matches + decision at the FAR=1e-5 threshold.

Usage:  DLF_NO_MEM_ARENA=1 PYTHONPATH=src python3 scripts/demo_recognition.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from datalake_face.detector import FaceDetector  # noqa: E402
from datalake_face.geometry import align_arcface  # noqa: E402
from datalake_face.policy import identify_tau_for_gallery, identify_thresholds  # noqa: E402
from datalake_face.recognizer import cosine_similarity, load_recognizer  # noqa: E402
from datalake_face.types import IdentifyPolicy  # noqa: E402

LFW = ROOT / "eval" / "datasets" / "lfw" / "lfw-deepfunneled"


def pick_people(n=3, min_imgs=4):
    out = []
    for d in sorted(LFW.iterdir()):
        if d.is_dir() and len(list(d.glob("*.jpg"))) >= min_imgs:
            out.append(d)
        if len(out) >= n:
            break
    return out


def main():
    if not LFW.exists():
        raise SystemExit("LFW images not found; run the eval download first.")
    det = FaceDetector(model_dir=str(ROOT / "models"), allow_download=False)
    rec = load_recognizer(str(ROOT / "models"))
    print(f"recognizer: {Path(rec.model_path).name}  fallback={rec.is_fallback}\n")

    def embed(path):
        img = cv2.imread(str(path))
        d = det.detect_largest(img)
        if d is None:
            return None
        return rec.embed(align_arcface(img, d.landmarks))

    people = pick_people(3, min_imgs=4)
    gallery = {}      # name -> pooled template
    probe_path = None
    probe_name = None
    for i, d in enumerate(people):
        imgs = sorted(d.glob("*.jpg"))
        enroll_imgs, held_out = imgs[:3], imgs[3]
        embs = [e for e in (embed(p) for p in enroll_imgs) if e is not None]
        pooled = np.mean(np.stack(embs), axis=0)
        pooled = pooled / (np.linalg.norm(pooled) + 1e-12)
        gallery[d.name] = pooled.astype(np.float32)
        print(f"enrolled {d.name:24s} from {len(embs)} photos")
        if i == 0:
            probe_path, probe_name = held_out, d.name
    print()

    # Identify the held-out probe of person #1 against the gallery.
    q = embed(probe_path)
    th = identify_thresholds(IdentifyPolicy.STANDARD)
    tau = identify_tau_for_gallery(th.tau_identify, len(gallery))
    scored = sorted(((cosine_similarity(q, t), name) for name, t in gallery.items()),
                    reverse=True)

    print(f"PROBE: held-out photo of {probe_name}")
    print(f"gallery size = {len(gallery)}  ->  tau_identify = {tau:.3f} "
          f"(margin {th.margin})\n")
    print("ranked matches:")
    for score, name in scored:
        print(f"   {name:24s} cosine = {score:+.4f}")
    top_s, top_n = scored[0]
    second = scored[1][0] if len(scored) > 1 else -1.0
    accept = top_s >= tau and (top_s - second) >= th.margin
    print(f"\nDECISION: {'MATCH -> ' + top_n if accept else 'NO MATCH (below tau/margin)'}")
    print(f"  correct identity? {'YES' if (accept and top_n == probe_name) else 'NO'}")


if __name__ == "__main__":
    main()
