"""Tests for the new 3D-mask PAD pathway."""

import cv2
import numpy as np
import pytest

from datalake_face.liveness import Heuristic3DPAD, load_3d_pad


def _synth_face_sequence(n=5, with_motion=True, with_speckle=True, seed=0):
    """A 'real face' synth: small per-region decorrelated motion + speckle
    scattered ONLY on the face oval (matching how skin specular dots look
    in actual capture)."""
    rs = np.random.RandomState(seed)
    frames = []
    base = (np.ones((112, 112, 3), dtype=np.uint8) * 130)
    cv2.ellipse(base, (56, 56), (38, 50), 0, 0, 360, (110, 110, 110), -1)
    if with_speckle:
        # Speckle confined to the face oval — uniform [-25,25] from center.
        for _ in range(120):
            dy = int(rs.normal(0, 12))
            dx = int(rs.normal(0, 10))
            y, x = 56 + dy, 56 + dx
            if 0 <= y < 112 and 0 <= x < 112:
                cv2.circle(base, (x, y), 1, (255, 255, 255), -1)
    for i in range(n):
        f = base.copy()
        if with_motion:
            # Move each region independently by 2–4 px (above the motion
            # floor in the PAD heuristic).
            for region in [(20, 20, 90, 40), (10, 50, 50, 80),
                           (60, 50, 100, 80), (35, 85, 80, 105)]:
                dx, dy = rs.randint(-4, 5, size=2)
                M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
                x0, y0, x1, y1 = region
                sub = f[y0:y1, x0:x1]
                sub_warped = cv2.warpAffine(
                    sub, M, (sub.shape[1], sub.shape[0]),
                    borderMode=cv2.BORDER_REFLECT,
                )
                f[y0:y1, x0:x1] = sub_warped
        frames.append(f)
    return frames


def _synth_mask_sequence(n=5, seed=0):
    """A 'rigid mask' synth: uniform translation, no speckle dispersion."""
    rs = np.random.RandomState(seed)
    base = (np.ones((112, 112, 3), dtype=np.uint8) * 130)
    cv2.ellipse(base, (56, 56), (38, 50), 0, 0, 360, (110, 110, 110), -1)
    # One big diffuse highlight (typical glossy silicone reflection).
    cv2.ellipse(base, (60, 50), (10, 6), 0, 0, 360, (250, 250, 250), -1)
    frames = []
    for i in range(n):
        dx, dy = rs.randint(-2, 3, size=2)
        M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        warped = cv2.warpAffine(base, M, (112, 112),
                                borderMode=cv2.BORDER_REFLECT)
        frames.append(warped)
    return frames


def test_heuristic_3dpad_real_score_higher_than_mask():
    pad = Heuristic3DPAD()
    real_score = pad.p_real(_synth_face_sequence(seed=1))
    mask_score = pad.p_real(_synth_mask_sequence(seed=1))
    assert real_score > mask_score, (real_score, mask_score)


def test_heuristic_3dpad_in_unit_range():
    pad = Heuristic3DPAD()
    for seed in range(5):
        s = pad.p_real(_synth_face_sequence(seed=seed))
        assert 0.0 <= s <= 1.0


def test_heuristic_3dpad_short_sequence_defaults_neutral():
    pad = Heuristic3DPAD()
    s = pad.p_real(_synth_face_sequence(n=2))
    # Documented behavior: < 3 frames → conservative high (let 2D decide).
    assert 0.85 <= s <= 1.0


def test_load_3d_pad_returns_fallback_when_missing(tmp_path):
    pad = load_3d_pad(model_dir=str(tmp_path))
    assert pad.is_fallback
