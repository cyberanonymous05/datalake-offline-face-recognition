#!/usr/bin/env python3
"""
Passive PAD — MiniFASNet-V2 + V1SE ensemble, measured via the model's OWN
native pipeline (Silent-Face: RetinaFace detector → scale crop → 2-model
softmax sum → argmax; label 1 = real).

Why a separate harness: the bundled `Heuristic2DPAD` is a weak fallback, and
the trained MiniFASNet does NOT discriminate when fed our YuNet+aligned crop
(it needs Silent-Face's own detector + scale-specific crop). Run through the
*native* pipeline it works: this script measures it so the passive PAD has a
real number, not a claim.

Requires the Silent-Face clone + weights (produced by `scripts/fetch_models.sh`,
which clones minivision-ai/Silent-Face-Anti-Spoofing and downloads its 2
anti-spoof checkpoints + RetinaFace detector). Apache-2.0.

Measured:
  * bona-fide accept rate / BPCER on real LFW faces (large n),
  * the model authors' 3 labelled live/spoof samples (small n — the only
    labelled spoof captures on disk; a full APCER needs a real spoof set
    such as CelebA-Spoof).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SILENTFAS = ROOT / ".build" / "weights" / "SilentFAS"
LFW = ROOT / "eval" / "datasets" / "lfw" / "lfw-deepfunneled"
REPORT = ROOT / "eval" / "reports" / "pad_native.json"
N_BONAFIDE = 80


def main() -> None:
    if not (SILENTFAS / "test.py").exists():
        raise SystemExit(
            f"Silent-Face not found at {SILENTFAS}. Run scripts/fetch_models.sh "
            f"(clones minivision-ai/Silent-Face-Anti-Spoofing + weights)."
        )
    import cv2  # noqa: E402

    sys.path.insert(0, str(SILENTFAS))
    # AntiSpoofPredict loads its detector from a path relative to CWD.
    prev_cwd = os.getcwd()
    os.chdir(SILENTFAS)
    try:
        from src.anti_spoof_predict import AntiSpoofPredict  # noqa: E402
        from src.generate_patches import CropImage  # noqa: E402
        from src.utility import parse_model_name  # noqa: E402

        mt = AntiSpoofPredict(0)            # device_id; falls back to CPU
        cropper = CropImage()
        mdir = SILENTFAS / "resources" / "anti_spoof_models"
        models = [m for m in os.listdir(mdir) if m.endswith(".pth")]

        def is_live(img) -> bool:
            bbox = mt.get_bbox(img)
            pred = np.zeros((1, 3))
            for mn in models:
                h, w, _t, scale = parse_model_name(mn)
                crop = cropper.crop(org_img=img, bbox=bbox, scale=scale,
                                    out_w=w, out_h=h, crop=scale is not None)
                pred += mt.predict(crop, str(mdir / mn))
            return int(np.argmax(pred)) == 1   # Silent-Face convention: 1 = real

        # bona-fide: real LFW faces
        ids = [d for d in sorted(LFW.iterdir())
               if d.is_dir() and list(d.glob("*.jpg"))][:N_BONAFIDE]
        t0 = time.time()
        n = ok = 0
        for d in ids:
            img = cv2.imread(str(sorted(d.glob("*.jpg"))[0]))
            try:
                ok += 1 if is_live(img) else 0
                n += 1
            except Exception:
                pass
        bpcer = (n - ok) / n if n else None

        # labelled live/spoof samples shipped with the model
        samples = []
        sdir = SILENTFAS / "images" / "sample"
        for fn, label in [("image_T1.jpg", "live"),
                          ("image_F1.jpg", "spoof"), ("image_F2.jpg", "spoof")]:
            p = sdir / fn
            if not p.exists():
                continue
            pred = "live" if is_live(cv2.imread(str(p))) else "spoof"
            samples.append({"file": fn, "label": label, "pred": pred,
                            "correct": pred == label})
    finally:
        os.chdir(prev_cwd)

    report = {
        "suite": "pad-native-minifasnet",
        "pipeline": "Silent-Face RetinaFace detector + scale crop + "
                    "MiniFASNetV2(2.7)+V1SE(4.0) softmax-sum ensemble",
        "bona_fide": {"n": n, "accepted_live": ok,
                      "bpcer": bpcer, "seconds": round(time.time() - t0, 1)},
        "labelled_samples": samples,
        "labelled_samples_correct": sum(s["correct"] for s in samples),
        "labelled_samples_total": len(samples),
        "limitations": "Bona-fide on LFW (large n); only 3 labelled spoof "
                       "captures on disk, so a full APCER/AUC needs a real "
                       "spoof dataset (CelebA-Spoof). Integration into the SDK "
                       "= bundle this detector + crop + ensemble.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"bona-fide n={n} accepted_live={ok} "
          f"BPCER={None if bpcer is None else round(bpcer*100,1)}%")
    for s in samples:
        print(f"  {s['file']} ({s['label']}) -> {s['pred']} "
              f"{'OK' if s['correct'] else 'MISS'}")
    print(f"report -> {REPORT}")


if __name__ == "__main__":
    main()
