#!/usr/bin/env python3
"""
Convert the canonical LFW `pairs.csv` (6000 standard verification pairs)
into our eval harness's manifest.json. Images live at
`eval/datasets/lfw/lfw-deepfunneled/<Name>/<Name>_NNNN.jpg`.

The output manifest is `kind: "pairs"` so eval/run_eval.py picks it up
without any code change.
"""

import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
LFW  = ROOT / "eval" / "datasets" / "lfw"
IMG_DIR = LFW / "lfw-deepfunneled"
OUT_MANIFEST = LFW / "manifest.json"


def name_to_path(name: str, num: int) -> str:
    """e.g. ('Abel_Pacheco', 4) -> 'lfw-deepfunneled/Abel_Pacheco/Abel_Pacheco_0004.jpg'."""
    return f"lfw-deepfunneled/{name}/{name}_{int(num):04d}.jpg"


def main() -> None:
    pairs = []
    same = mismatch = skipped = 0
    with (LFW / "pairs.csv").open() as f:
        rdr = csv.reader(f)
        next(rdr)
        for row in rdr:
            row = [c.strip() for c in row if c.strip() != ""]
            if len(row) == 3:
                name, n1, n2 = row
                a = name_to_path(name, n1)
                b = name_to_path(name, n2)
                label = 1
            elif len(row) == 4:
                n1_name, n1_num, n2_name, n2_num = row
                a = name_to_path(n1_name, n1_num)
                b = name_to_path(n2_name, n2_num)
                label = 0
            else:
                skipped += 1; continue
            # Sanity-check that the images exist on disk.
            if not (LFW / a).exists() or not (LFW / b).exists():
                skipped += 1
                continue
            pairs.append([a, b, label])
            if label == 1: same += 1
            else: mismatch += 1

    manifest = {
        "kind":      "pairs",
        "source":    "LFW (Labeled Faces in the Wild), deep-funneled variant, "
                     "Internet Archive mirror archive.org/details/lfw-dataset",
        "license":   "Custom permissive (research+commercial, with attribution)",
        "n_same":    same,
        "n_mismatch": mismatch,
        "skipped":   skipped,
        "pairs":     pairs,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {OUT_MANIFEST.relative_to(ROOT)}: same={same} "
          f"mismatch={mismatch} skipped={skipped}")


if __name__ == "__main__":
    main()
