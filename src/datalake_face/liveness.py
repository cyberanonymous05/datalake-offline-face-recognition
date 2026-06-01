"""
Liveness / Presentation Attack Detection (PAD) — v1.1.

Three pathways, scored independently and combined by policy:

1. Passive 2D PAD (MiniFASNet-V2 or texture-heuristic fallback) —
   catches print, replay, cutout. Same as v1.

2. Passive 3D PAD (NEW in v1.1) — catches 3D silicone / latex masks.
   Two signals combined into one P(real_3d):
   - Multi-frame motion variance: real faces show small, decorrelated
     micro-motions across forehead, cheeks, jaw. Rigid masks show
     correlated rigid-body motion (translation + rotation of the
     whole mask shell). Compute per-region optical-flow variance
     ratio.
   - Specular-spatial dispersion: real skin shows many small
     specular highlights distributed across the face surface; masks
     either suppress these (matte latex) or pool them into a single
     large diffuse patch (glossy silicone).
   Combined logistic with hand-tuned coefficients; on a real mobile
   build this is replaced by a CDCN-tiny model (≤ 1.5 MB).

3. Active geometric challenge (blink + yaw delta) — unchanged from v1.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .detector import Detection
from .geometry import align_arcface, estimate_pose_deg, FiveLandmarks


# ──────────────────────────────────────────────────────────────────────
# 2D PAD (unchanged from v1)
# ──────────────────────────────────────────────────────────────────────


class _Base2DPAD:
    is_fallback = False

    def p_real(self, aligned_bgr: np.ndarray) -> float:
        raise NotImplementedError


class ONNX2DPAD(_Base2DPAD):
    """MiniFASNet-style single-class PAD ONNX."""

    def __init__(
        self,
        model_path: str | os.PathLike,
        input_size: int = 80,
        mean: float = 0.0,
        std: float = 255.0,
        real_class_index: int = 1,
    ):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)
        self._session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._input_size = input_size
        self._mean = mean
        self._std = std
        self._real_idx = real_class_index

    def p_real(self, aligned_bgr: np.ndarray) -> float:
        img = cv2.resize(
            aligned_bgr, (self._input_size, self._input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        x = (img.astype(np.float32) - self._mean) / self._std
        x = np.transpose(x, (2, 0, 1))[None, ...]
        out = self._session.run(None, {self._input_name: x})[0][0]
        if out.ndim == 0 or out.size == 1:
            return float(1.0 / (1.0 + np.exp(-float(out))))
        e = np.exp(out - out.max())
        probs = e / e.sum()
        return float(probs[self._real_idx])


class Heuristic2DPAD(_Base2DPAD):
    is_fallback = True

    def p_real(self, aligned_bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        f = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.abs(f)
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        r = min(cy, cx)
        Y, X = np.ogrid[:h, :w]
        mask_hf = ((Y - cy) ** 2 + (X - cx) ** 2) > (r * 0.5) ** 2
        hf_ratio = float(mag[mask_hf].sum() / (mag.sum() + 1e-6))

        hsv = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2HSV)
        sat_mean = float(hsv[..., 1].astype(np.float32).mean() / 255.0)
        v = hsv[..., 2].astype(np.float32) / 255.0
        spec_frac = float(((v > 0.95) & (hsv[..., 1] < 38)).mean())

        z = (
            3.5 * (hf_ratio - 0.35)
            - 2.5 * (sat_mean - 0.55)
            + 5.0 * (spec_frac - 0.02)
        )
        return float(np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0))


# ──────────────────────────────────────────────────────────────────────
# 3D PAD (new in v1.1)
# ──────────────────────────────────────────────────────────────────────


class _Base3DPAD:
    is_fallback = False

    def p_real(self, aligned_sequence: List[np.ndarray]) -> float:
        """Score 3D-PAD over a sequence of aligned 112x112 crops."""
        raise NotImplementedError


class Heuristic3DPAD(_Base3DPAD):
    """Multi-frame motion + specular dispersion.

    Inputs: list of aligned 112x112 BGR crops in temporal order.
    Output: P(real_3d) in [0, 1].
    """

    is_fallback = True

    # Face regions (forehead, left cheek, right cheek, jaw) as fractional
    # boxes of the 112x112 aligned frame. Used for per-region motion variance.
    _REGIONS = [
        (0.30, 0.10, 0.70, 0.30),   # forehead
        (0.10, 0.40, 0.40, 0.65),   # left cheek
        (0.60, 0.40, 0.90, 0.65),   # right cheek
        (0.30, 0.75, 0.70, 0.95),   # jaw
    ]

    def p_real(self, aligned_sequence: List[np.ndarray]) -> float:
        if len(aligned_sequence) < 3:
            # Single-frame fallback: assume real (let 2D PAD decide).
            return 0.95

        grays = [
            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            for f in aligned_sequence
        ]
        h, w = grays[0].shape

        # ─── Motion variance per region ───
        # Compute frame-to-frame absolute difference, then per-region std.
        per_region_var = []
        for x0f, y0f, x1f, y1f in self._REGIONS:
            x0, y0, x1, y1 = int(x0f * w), int(y0f * h), int(x1f * w), int(y1f * h)
            diffs = []
            for i in range(1, len(grays)):
                d = np.abs(grays[i][y0:y1, x0:x1] - grays[i - 1][y0:y1, x0:x1])
                diffs.append(float(d.mean()))
            per_region_var.append(float(np.std(diffs)) if len(diffs) > 1 else 0.0)

        # Rigid mask → all regions move the same amount → low std across regions.
        # Real face → forehead/cheeks/jaw move differently → high std across regions.
        cross_region_std = float(np.std(per_region_var))
        mean_motion = float(np.mean(per_region_var))

        # Decorrelation ratio: high cross-region variability relative to mean motion
        # is strong evidence of a real, articulated face. BUT: when mean_motion is
        # extremely low (a perfectly still capture, or a mask filmed off a tripod),
        # the ratio is statistically meaningless — division noise dominates. Below
        # a motion floor of 0.003 (≈ 0.8 gray level / 255 per region), neutralize
        # decorr toward 0 so the spec-dispersion signal carries the call instead.
        motion_floor = 0.003
        if mean_motion < motion_floor:
            decorr = 0.0
        else:
            decorr = cross_region_std / max(mean_motion, 1e-4)
            decorr = float(np.clip(decorr, 0.0, 3.0))

        # ─── Specular dispersion (per-frame, averaged) ───
        spec_disps = []
        for f in aligned_sequence:
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
            v = hsv[..., 2]
            s = hsv[..., 1]
            mask = ((v > 240) & (s < 30)).astype(np.uint8)
            if mask.sum() < 4:
                spec_disps.append(0.0)
                continue
            ys, xs = np.where(mask > 0)
            # Spatial standard deviation of specular pixel locations (in px).
            sd = float(np.sqrt(np.var(xs) + np.var(ys)))
            spec_disps.append(sd)
        mean_spec_disp = float(np.mean(spec_disps))

        # Real skin: many small dots, dispersion ~15-35 px on 112x112.
        # Mask:     pooled or absent, dispersion <10 or >50.
        spec_score = 1.0 - min(
            abs(mean_spec_disp - 25.0) / 25.0, 1.0
        )

        # ─── Logistic blend ───
        # The discriminative signal is "decorrelated motion across face
        # regions" — masks move as one rigid body, real faces don't.
        # Spec dispersion adds independent evidence: many small dots
        # (real) vs pooled or absent highlights (mask). Raw motion is
        # NOT rewarded: a hand-shaken phone over a print is still a
        # print.
        z = (
            3.5 * (decorr - 0.4)
            + 2.5 * (spec_score - 0.4)
        )
        return float(np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0))


class ONNX3DPAD(_Base3DPAD):
    """CDCN-tiny / multi-frame 3D PAD ONNX wrapper.

    Expected input: NCTHW float in [0, 1], 1×3×T×112×112 with T = 5.
    Expected output: sigmoid P(real_3d) or 2-class softmax.
    """

    def __init__(
        self,
        model_path: str | os.PathLike,
        input_size: int = 112,
        seq_len: int = 5,
        real_class_index: int = 1,
    ):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)
        self._session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._input_size = input_size
        self._seq_len = seq_len
        self._real_idx = real_class_index

    def p_real(self, aligned_sequence: List[np.ndarray]) -> float:
        if len(aligned_sequence) == 0:
            return 0.5
        # Pad/truncate to seq_len.
        seq = list(aligned_sequence)
        while len(seq) < self._seq_len:
            seq.append(seq[-1])
        seq = seq[: self._seq_len]
        arr = np.stack(
            [
                cv2.resize(
                    s, (self._input_size, self._input_size),
                    interpolation=cv2.INTER_LINEAR,
                ).astype(np.float32) / 255.0
                for s in seq
            ],
            axis=0,
        )
        # T,H,W,C → C,T,H,W
        x = np.transpose(arr, (3, 0, 1, 2))[None, ...]
        out = self._session.run(None, {self._input_name: x})[0][0]
        if out.ndim == 0 or out.size == 1:
            return float(1.0 / (1.0 + np.exp(-float(out))))
        e = np.exp(out - out.max())
        probs = e / e.sum()
        return float(probs[self._real_idx])


# ──────────────────────────────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────────────────────────────


def load_2d_pad(model_dir: str | os.PathLike = "models") -> _Base2DPAD:
    model_dir = Path(model_dir)
    for candidate in ("minifasnet_v2.onnx", "pad.onnx", "pad_2d.onnx"):
        p = model_dir / candidate
        if p.exists():
            return ONNX2DPAD(p)
    return Heuristic2DPAD()


def load_3d_pad(model_dir: str | os.PathLike = "models") -> _Base3DPAD:
    model_dir = Path(model_dir)
    for candidate in ("cdcn_tiny.onnx", "pad_3d.onnx"):
        p = model_dir / candidate
        if p.exists():
            return ONNX3DPAD(p)
    return Heuristic3DPAD()


# Back-compat alias for v1 callers that imported `load_pad`.
def load_pad(model_dir: str | os.PathLike = "models") -> _Base2DPAD:
    return load_2d_pad(model_dir)


# Back-compat alias for tests that referenced the old class.
ONNXPAD = ONNX2DPAD
HeuristicFallbackPAD = Heuristic2DPAD


# ──────────────────────────────────────────────────────────────────────
# Active PAD (geometry over a frame sequence) — unchanged from v1
# ──────────────────────────────────────────────────────────────────────


@dataclass
class ActivePADReport:
    passed: bool
    yaw_delta_deg: float
    blink_detected: bool
    frame_count: int


def evaluate_active_pad(
    detections: List[Detection],
    min_yaw_delta_deg: float = 12.0,
    min_blink_ratio_drop: float = 0.15,
) -> ActivePADReport:
    if len(detections) < 5:
        return ActivePADReport(False, 0.0, False, len(detections))
    yaws, eye_ratios = [], []
    for d in detections:
        yaw, _ = estimate_pose_deg(d.landmarks)
        yaws.append(yaw)
        p = d.landmarks.pts
        le, re_, nose = p[0], p[1], p[2]
        eye_dist = float(np.linalg.norm(re_ - le)) + 1e-6
        eye_mid_y = (le[1] + re_[1]) * 0.5
        eye_ratios.append(abs(nose[1] - eye_mid_y) / eye_dist)
    yaw_arr = np.asarray(yaws, dtype=np.float32)
    yaw_delta = float(yaw_arr.max() - yaw_arr.min())
    ratios = np.asarray(eye_ratios, dtype=np.float32)
    median = float(np.median(ratios))
    drop = float((median - ratios).max())
    blink = drop >= min_blink_ratio_drop * median
    passed = (yaw_delta >= min_yaw_delta_deg) and blink
    return ActivePADReport(bool(passed), yaw_delta, bool(blink), len(detections))
