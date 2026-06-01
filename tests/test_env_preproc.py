"""Tests for environmental preprocessing."""

import cv2
import numpy as np

from datalake_face.env_preproc import (
    clahe_luma,
    gamma_normalize,
    preprocess_frame,
    remove_glare,
    select_best_frames,
)


def _make_dark_image(size=120):
    rs = np.random.RandomState(0)
    base = (rs.rand(size, size, 3) * 80).astype(np.uint8)
    return base


def _make_bright_image(size=120):
    rs = np.random.RandomState(1)
    base = (180 + rs.rand(size, size, 3) * 60).astype(np.uint8).clip(0, 255).astype(np.uint8)
    return base


def test_clahe_preserves_shape_and_dtype():
    img = _make_dark_image()
    out = clahe_luma(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_clahe_lifts_dark_image_mean():
    img = _make_dark_image()
    out = clahe_luma(img)
    g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()
    g1 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()
    assert g1 > g0


def test_gamma_normalize_pulls_dark_toward_128():
    img = _make_dark_image()
    out = gamma_normalize(img)
    mean = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()
    assert mean > 80, mean


def test_gamma_normalize_pulls_bright_toward_128():
    img = _make_bright_image()
    out = gamma_normalize(img)
    mean = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()
    assert mean < 200, mean


def test_gamma_skips_near_target():
    img = (np.ones((50, 50, 3), dtype=np.uint8) * 130).astype(np.uint8)
    out = gamma_normalize(img)
    # Within the skip band; should be identical.
    assert (out == img).all()


def test_remove_glare_small_glare_inpainted():
    img = (np.ones((100, 100, 3), dtype=np.uint8) * 100).astype(np.uint8)
    # Add a 5x5 glare patch (saturated white, near-zero saturation).
    img[40:45, 40:45] = [255, 255, 255]
    out, rep = remove_glare(img)
    assert rep.inpainted
    # The inpainted region should no longer be pure white.
    assert out[42, 42, 0] < 250


def test_remove_glare_too_large_skipped():
    img = (np.ones((100, 100, 3), dtype=np.uint8) * 255).astype(np.uint8)
    out, rep = remove_glare(img)
    # Glare covers ~100% — that's overexposure, skip inpaint.
    assert not rep.inpainted


def test_preprocess_combines_all():
    img = _make_dark_image()
    out, rep = preprocess_frame(img)
    assert out.shape == img.shape
    assert rep.applied_clahe
    assert rep.applied_gamma


def test_best_frame_selection_orders_by_score():
    items = [(0.3, "a"), (0.9, "b"), (0.5, "c"), (0.1, "d")]
    top2 = select_best_frames(items, 2)
    assert top2 == ["b", "c"]


def test_best_frame_selection_handles_empty():
    assert select_best_frames([], 5) == []
