"""
Face detection + 5-point landmark extraction.

Production C++ core: MediaPipe BlazeFace (Apache-2.0) TFLite.
Python reference: OpenCV YuNet (MIT) ONNX. Same outputs (bbox + 5 lm)
so the pipeline above the detector is identical.

The detector is the ONLY component allowed to touch the network, and
only at SDK setup time (to fetch the weights file once). At inference
time the SDK never opens a socket.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .geometry import FiveLandmarks


# Permissive-licensed YuNet weights, mirrored from opencv_zoo (MIT).
_YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
_YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"


@dataclass
class Detection:
    """One face: bbox (x,y,w,h) and 5 landmarks in pixel space, plus score."""
    bbox: Tuple[float, float, float, float]
    landmarks: FiveLandmarks
    score: float


class FaceDetector:
    """Thin wrapper around OpenCV's YuNet ``FaceDetectorYN``.

    Owns a single detector instance reused across frames. The input size
    is updated dynamically — YuNet supports arbitrary resolutions.
    """

    def __init__(
        self,
        model_dir: str | os.PathLike = "models",
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5,
        allow_download: bool = True,
    ):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / _YUNET_FILENAME
        if not self.model_path.exists():
            if not allow_download:
                raise FileNotFoundError(
                    f"YuNet weights missing at {self.model_path}; "
                    f"set allow_download=True or place the file manually."
                )
            self._download_weights()

        self._det = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),  # placeholder, reset per-frame
            score_threshold,
            nms_threshold,
            top_k,
        )

    def _download_weights(self) -> None:
        tmp = self.model_path.with_suffix(self.model_path.suffix + ".part")
        with urllib.request.urlopen(_YUNET_URL, timeout=30) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
        tmp.rename(self.model_path)

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return []
        out: List[Detection] = []
        for row in faces:
            # YuNet row: [x, y, w, h, le_x, le_y, re_x, re_y, n_x, n_y,
            #              lm_x, lm_y, rm_x, rm_y, score]
            bbox = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            lm = FiveLandmarks(np.array(
                [
                    [row[4], row[5]],
                    [row[6], row[7]],
                    [row[8], row[9]],
                    [row[10], row[11]],
                    [row[12], row[13]],
                ],
                dtype=np.float32,
            ))
            out.append(Detection(bbox=bbox, landmarks=lm, score=float(row[14])))
        return out

    def detect_largest(self, frame_bgr: np.ndarray) -> Optional[Detection]:
        dets = self.detect(frame_bgr)
        if not dets:
            return None
        return max(dets, key=lambda d: d.bbox[2] * d.bbox[3])
