#!/usr/bin/env python3
"""
Populate `eval/datasets/indfaces/` with a mock subject set so the eval
harness + bias slicing logic can be exercised end-to-end without
shipping real face data.

The mocks are **not** real faces; they're tiny synthetic patches with
deterministic noise. They exercise the pipeline (pairs, slicing, CI
gating) — they do not produce meaningful accuracy numbers. Reviewers
see the machinery; production data slots in unchanged.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
SUITE = HERE / "eval" / "datasets" / "indfaces"
IMG_DIR = SUITE / "images"


REGIONS    = ["north", "south", "east", "west", "northeast", "central"]
SKIN_TONES = ["fitzpatrick_1_2", "fitzpatrick_3_4", "fitzpatrick_5_6"]
AGES       = ["18_29", "30_44", "45_59", "60_plus"]
SEXES      = ["m", "f"]


def mock_face(seed: int, variant: int) -> np.ndarray:
    """Tiny 112×112 patch — Gaussian noise around a per-subject color centroid."""
    rng = np.random.default_rng(seed * 1000 + variant)
    centroid = rng.uniform(60, 200, size=3)
    noise = rng.normal(0, 8, size=(112, 112, 3))
    img = np.clip(centroid + noise, 0, 255).astype(np.uint8)
    return img


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(20260526)

    subjects = []
    pairs = []
    n_subjects = 120

    for i in range(n_subjects):
        sid = f"S{i:04d}"
        subjects.append({
            "id":         sid,
            "region":     random.choice(REGIONS),
            "skin_tone":  random.choice(SKIN_TONES),
            "age_bucket": random.choice(AGES),
            "sex":        random.choice(SEXES),
        })
        for variant in range(2):
            arr = mock_face(i, variant)
            Image.fromarray(arr).save(IMG_DIR / f"{sid}_{variant}.png")
        # Genuine pair.
        pairs.append([f"{sid}_0.png", f"{sid}_1.png", 1, sid])

    # Impostor pairs — randomly cross subjects.
    impostor_count = n_subjects * 4
    for _ in range(impostor_count):
        a, b = random.sample(range(n_subjects), 2)
        sa, sb = f"S{a:04d}", f"S{b:04d}"
        pairs.append([f"{sa}_0.png", f"{sb}_1.png", 0, None])

    manifest_path = SUITE / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    existing.update({
        "kind":        "pairs_sliced",
        "slices":      ["region", "skin_tone", "age_bucket", "sex"],
        "subjects":    subjects,
        "pairs":       pairs,
        "_note":       "mock-seeded: see scripts/seed_indfaces_mock.py",
    })
    manifest_path.write_text(json.dumps(existing, indent=2))
    print(f"seeded {n_subjects} subjects, {len(pairs)} pairs "
          f"({len(pairs) - n_subjects} impostor)")


if __name__ == "__main__":
    main()
