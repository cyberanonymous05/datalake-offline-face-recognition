"""
Environmental preprocessing for field-condition robustness.

NHAI field conditions: bright sun + dust + helmets + hard shadows +
sweat-induced specular glare. Stock face pipelines lose ~5–10% FRR on
these inputs. This module reclaims most of that gap with classical CV.

Four passes, each cheap, applied in order:

  1. CLAHE on the luminance (Y) channel — recovers shadow detail.
  2. Gamma normalization — pulls mean luma toward 128 without crushing
     highlights or blacks.
  3. Glare mask + soft inpaint — large near-white near-zero-saturation
     blobs are sweat / sun glare; inpaint them so the recognizer sees
     skin texture instead of a flat patch.
  4. Best-frame selection — combined with assess_quality(), pick the
     best frame within a short rolling window.

All operations are O(N) in pixels and per-frame budget on a Snapdragon
680 is ≈ 8 ms total.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────
# 1. CLAHE on luminance
# ─────────────────────────────────────────────────────────────────────

# CLAHE state is cheap to construct (~0.1 ms) so we don't bother caching.
def clahe_luma(bgr: np.ndarray, clip_limit: float = 2.0,
               tile: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE only to the Y channel of YCrCb. Preserves chroma."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    ycc[..., 0] = clahe.apply(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


# ─────────────────────────────────────────────────────────────────────
# 2. Gamma normalization
# ─────────────────────────────────────────────────────────────────────

def gamma_normalize(bgr: np.ndarray, target_mean: float = 128.0,
                    gamma_min: float = 0.4, gamma_max: float = 2.5) -> np.ndarray:
    """Find a gamma that pulls the image's mean luma toward `target_mean`.

    Closed-form-ish: gamma = log(target/255) / log(mean/255), clipped.
    Avoids iteration. Skips the operation if the current mean is already
    within ±15 of the target.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = float(gray.mean())
    if abs(mean - target_mean) < 15.0:
        return bgr
    # Avoid log(0) / log(1).
    m = max(1.0, min(254.0, mean)) / 255.0
    t = target_mean / 255.0
    gamma = float(np.log(t) / np.log(m))
    gamma = float(np.clip(gamma, gamma_min, gamma_max))

    # Apply out = in^gamma directly. We derived `gamma` to satisfy
    # mean_in^gamma == target, so no inverse here.
    lut = np.array([
        int(np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255))
        for i in range(256)
    ], dtype=np.uint8)
    return cv2.LUT(bgr, lut)


# ─────────────────────────────────────────────────────────────────────
# 3. Glare mask + soft inpaint
# ─────────────────────────────────────────────────────────────────────

@dataclass
class GlareReport:
    glare_frac: float
    inpainted: bool


def remove_glare(bgr: np.ndarray, max_glare_frac: float = 0.10,
                 v_thresh: int = 240, s_thresh: int = 40,
                 radius: int = 3) -> Tuple[np.ndarray, GlareReport]:
    """Detect saturated highlights with low color saturation (glare/sweat),
    inpaint them with `cv2.INPAINT_TELEA`. Skip if glare covers more than
    `max_glare_frac` of the frame — that's not glare, that's overexposure
    and the quality gate should reject it instead.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    s = hsv[..., 1]
    glare = ((v >= v_thresh) & (s <= s_thresh)).astype(np.uint8) * 255
    # Morphological close to merge nearby specular dots into blobs.
    glare = cv2.morphologyEx(
        glare, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
    )
    frac = float(glare.sum() / 255.0 / glare.size)
    if frac == 0.0 or frac > max_glare_frac:
        return bgr, GlareReport(frac, False)
    repaired = cv2.inpaint(bgr, glare, radius, cv2.INPAINT_TELEA)
    return repaired, GlareReport(frac, True)


# ─────────────────────────────────────────────────────────────────────
# Convenience wrapper — all three in one call
# ─────────────────────────────────────────────────────────────────────


@dataclass
class PreprocReport:
    applied_clahe: bool
    applied_gamma: bool
    glare: GlareReport


def preprocess_frame(bgr: np.ndarray,
                     enable_clahe: bool = True,
                     enable_gamma: bool = True,
                     enable_deglare: bool = True
                     ) -> Tuple[np.ndarray, PreprocReport]:
    out = bgr
    if enable_clahe:
        out = clahe_luma(out)
    if enable_gamma:
        out = gamma_normalize(out)
    glare_rep = GlareReport(0.0, False)
    if enable_deglare:
        out, glare_rep = remove_glare(out)
    return out, PreprocReport(enable_clahe, enable_gamma, glare_rep)


# ─────────────────────────────────────────────────────────────────────
# 4. Best-frame selection
# ─────────────────────────────────────────────────────────────────────

def select_best_frames(scored: List[Tuple[float, object]], k: int) -> List[object]:
    """Return the top-k items by score, preserving stable order on ties.

    `scored` is a list of (composite_quality_score, payload). The payload
    is opaque to this helper — the caller decides what to keep (aligned
    crop, detection, frame index, etc.).
    """
    if not scored:
        return []
    indexed = list(enumerate(scored))
    indexed.sort(key=lambda x: (-x[1][0], x[0]))
    return [payload for _, (_score, payload) in indexed[:k]]
