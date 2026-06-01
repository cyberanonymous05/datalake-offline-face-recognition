"""Synthetic presentation attacks for a CONTROLLED PAD evaluation.
NOT real spoof capture: these simulate the dominant artifacts of print
and screen-replay attacks (lost high-freq detail; moiré/screen-door;
gamma/specular shift) so the existing PAD heuristic can be measured. A
real field PAD number needs CelebA-Spoof (see scripts/fetch_models.sh)."""
from __future__ import annotations
import cv2
import numpy as np


def make_print_attack(bgr: np.ndarray) -> np.ndarray:
    """Print attack: recapture of a paper print loses high-freq texture and
    adds JPEG blockiness + a slight matte gamma."""
    x = cv2.GaussianBlur(bgr, (3, 3), 0.9)
    ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 18])
    x = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else x
    x = np.clip(((x / 255.0) ** 1.15) * 255.0, 0, 255).astype(np.uint8)
    return x


def make_replay_attack(bgr: np.ndarray) -> np.ndarray:
    """Screen replay: adds a moiré / screen-door grid + a specular band +
    a cool gamma, the hallmarks of filming a display."""
    h, w = bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    moire = (8.0 * np.sin(2 * np.pi * xx / 3.0) + 8.0 * np.sin(2 * np.pi * yy / 3.0))
    x = bgr.astype(np.float32) + moire[..., None]
    band = np.clip(1.0 - np.abs(yy / h - 0.35) * 6.0, 0, 1)[..., None]
    x = x + band * 40.0
    x = np.clip(((np.clip(x, 0, 255) / 255.0) ** 0.92) * 255.0, 0, 255)
    return x.astype(np.uint8)
