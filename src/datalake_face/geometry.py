"""
Quality gating + ArcFace 5-point similarity alignment.

The reference 5-point template comes from InsightFace / ArcFace:
    [
      (38.2946, 51.6963),   # left eye
      (73.5318, 51.5014),   # right eye
      (56.0252, 71.7366),   # nose
      (41.5493, 92.3655),   # left mouth
      (70.7299, 92.2041),   # right mouth
    ]
This is the canonical 112x112 destination used by every public ArcFace
checkpoint, including EdgeFace and MobileFaceNet. Do not change it.

Pose estimation here is geometric (no model): yaw from eye-x asymmetry
relative to nose, pitch from nose-y relative to eye/mouth midpoints.
Adequate for a quality gate; full FaceMesh-based pose is reserved for
the active liveness fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from .types import ReasonCode

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

ARCFACE_REF_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

ALIGNED_SIZE = 112

# Quality-gate thresholds (mirrors spec §5 table)
MIN_FACE_PX = 120
MAX_YAW_DEG = 25.0
MAX_PITCH_DEG = 25.0
MIN_BLUR_VAR = 80.0
MIN_LUMA = 30.0
MAX_LUMA = 225.0
OFF_CENTER_FRAC = 0.35  # face center must be within ±35% of frame center


# ──────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FiveLandmarks:
    """Pixel-space 5-point landmarks: left_eye, right_eye, nose, l_mouth, r_mouth."""
    pts: np.ndarray  # shape (5, 2) float32

    def __post_init__(self):
        if self.pts.shape != (5, 2):
            raise ValueError(f"FiveLandmarks expects (5,2), got {self.pts.shape}")


@dataclass
class QualityReport:
    ok: bool
    score: float                    # 0..1 composite
    face_px: float
    yaw_deg: float
    pitch_deg: float
    blur_var: float
    mean_luma: float
    center_offset_frac: float
    reasons: list                   # list[ReasonCode]


# ──────────────────────────────────────────────────────────────────────
# Pose estimation (cheap geometric)
# ──────────────────────────────────────────────────────────────────────


def estimate_pose_deg(lm: FiveLandmarks) -> Tuple[float, float]:
    """Return (yaw_deg, pitch_deg). Crude but stable.

    yaw  ∝ asymmetry of (nose - eye_center) along x, scaled by eye distance.
    pitch ∝ vertical position of nose between eye-midpoint and mouth-midpoint.
    """
    p = lm.pts
    le, re, nose, lm_, rm_ = p[0], p[1], p[2], p[3], p[4]

    eye_mid = (le + re) * 0.5
    eye_dist = float(np.linalg.norm(re - le)) + 1e-6
    # Yaw: how far is nose-x from eye-mid-x relative to half eye-distance?
    yaw_norm = (nose[0] - eye_mid[0]) / (eye_dist * 0.5)
    yaw_deg = float(np.clip(yaw_norm * 35.0, -90.0, 90.0))  # 35° per unit -> sensitive

    mouth_mid = (lm_ + rm_) * 0.5
    face_h = float(mouth_mid[1] - eye_mid[1]) + 1e-6
    # Pitch: nose-y relative position between eyes and mouth. 0.5 = neutral.
    rel = (nose[1] - eye_mid[1]) / face_h
    pitch_deg = float(np.clip((rel - 0.5) * 90.0, -90.0, 90.0))

    return yaw_deg, pitch_deg


# ──────────────────────────────────────────────────────────────────────
# Quality gate
# ──────────────────────────────────────────────────────────────────────


def assess_quality(
    frame_bgr: np.ndarray,
    bbox_xywh: Tuple[float, float, float, float],
    lm: FiveLandmarks,
) -> QualityReport:
    """Run the quality-gate rules on one frame. No model calls."""
    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = bbox_xywh
    face_px = float(min(w, h))

    reasons = []
    if face_px < MIN_FACE_PX:
        reasons.append(ReasonCode.FACE_TOO_SMALL)

    yaw, pitch = estimate_pose_deg(lm)
    if abs(yaw) > MAX_YAW_DEG or abs(pitch) > MAX_PITCH_DEG:
        reasons.append(ReasonCode.EXTREME_POSE)

    # Crop for sharpness + luma.
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(w_img, int(x + w))
    y1 = min(h_img, int(y + h))
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        reasons.append(ReasonCode.NO_FACE)
        return QualityReport(False, 0.0, face_px, yaw, pitch, 0.0, 0.0, 1.0, reasons)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_var < MIN_BLUR_VAR:
        reasons.append(ReasonCode.BLURRY)

    mean_luma = float(gray.mean())
    if mean_luma < MIN_LUMA:
        reasons.append(ReasonCode.LOW_LIGHT)
    elif mean_luma > MAX_LUMA:
        reasons.append(ReasonCode.OVEREXPOSED)

    # Off-center
    cx = x + w * 0.5
    cy = y + h * 0.5
    off_x = abs(cx - w_img * 0.5) / max(1.0, w_img * 0.5)
    off_y = abs(cy - h_img * 0.5) / max(1.0, h_img * 0.5)
    center_offset = max(off_x, off_y)
    if center_offset > OFF_CENTER_FRAC:
        reasons.append(ReasonCode.OFF_CENTER)

    # Composite 0..1 score: each axis contributes equally, soft penalties.
    def soft(x, lo, hi):
        # 0 at lo, 1 at hi, clamped
        if hi == lo:
            return 1.0
        return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))

    s_face = soft(face_px, MIN_FACE_PX, 240.0)
    s_pose = 1.0 - max(abs(yaw), abs(pitch)) / 45.0
    s_pose = float(np.clip(s_pose, 0.0, 1.0))
    s_blur = soft(blur_var, MIN_BLUR_VAR, 300.0)
    s_luma = 1.0 - abs(mean_luma - 128.0) / 128.0
    s_luma = float(np.clip(s_luma, 0.0, 1.0))
    s_center = 1.0 - center_offset
    s_center = float(np.clip(s_center, 0.0, 1.0))

    score = float(np.mean([s_face, s_pose, s_blur, s_luma, s_center]))
    ok = len(reasons) == 0
    return QualityReport(ok, score, face_px, yaw, pitch, blur_var, mean_luma, center_offset, reasons)


# ──────────────────────────────────────────────────────────────────────
# 5-point similarity alignment to 112x112
# ──────────────────────────────────────────────────────────────────────


def align_arcface(frame_bgr: np.ndarray, lm: FiveLandmarks) -> np.ndarray:
    """Warp `frame_bgr` so that the 5 landmarks map to ARCFACE_REF_112.

    Returns a (112,112,3) uint8 BGR image. Deterministic.
    Uses cv2.estimateAffinePartial2D (RANSAC=False) to get a similarity
    transform; this matches the InsightFace reference implementation.
    """
    src = lm.pts.astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        src, ARCFACE_REF_112, method=cv2.LMEDS
    )
    if M is None:
        # Fall back to a manually computed similarity (Umeyama).
        M = _umeyama_similarity(src, ARCFACE_REF_112)
    aligned = cv2.warpAffine(
        frame_bgr, M, (ALIGNED_SIZE, ALIGNED_SIZE),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2D Umeyama similarity transform (rotation+scale+translation).

    Returns a 2x3 affine matrix mapping src->dst. Used as a deterministic
    fallback if OpenCV's RANSAC-free estimator fails (rare with 5 points).
    """
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = dst_demean.T @ src_demean / src.shape[0]
    U, S, Vt = np.linalg.svd(A)
    d = np.ones(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    var_src = (src_demean ** 2).sum() / src.shape[0]
    scale = (S * d).sum() / (var_src + 1e-12)
    T = np.eye(3, dtype=np.float32)
    T[:2, :2] = scale * R
    T[:2, 2] = dst_mean - scale * R @ src_mean
    return T[:2, :].astype(np.float32)
