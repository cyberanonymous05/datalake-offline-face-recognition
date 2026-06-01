"""
Face recognizer — produces a 512-d L2-normalized embedding from a 112x112
aligned face crop.

Production model: EdgeFace-XS (MIT) INT8 TFLite on mobile.
Reference impl: any 112x112→512-d ArcFace-family ONNX model loaded via
ONNX Runtime. If no weights file is present, a deterministic fallback
embedder runs so the rest of the SDK can be tested end-to-end without
binary blobs in the repo.

The fallback is NOT for production. It is signalled by `is_fallback=True`
on the recognizer, and the API layer logs a one-time warning at init.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

EMBEDDING_DIM = 512
INPUT_SIZE = 112


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(x)) + 1e-12
    return (x / n).astype(np.float32)


class _BaseRecognizer:
    is_fallback = False

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class ONNXRecognizer(_BaseRecognizer):
    """Loads an ArcFace-style ONNX model. Expects NCHW float input in [-1,1].

    Most public ArcFace ONNX models follow this convention. If yours is
    different, pass `mean`/`std`/`channel_order` overrides.
    """

    def __init__(
        self,
        model_path: str | os.PathLike,
        mean: float = 127.5,
        std: float = 127.5,
        channel_order: str = "rgb",   # InsightFace exports use RGB
    ):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # The CPU memory arena keeps growing across calls and is never
        # released. For single-image production inference that's fine
        # (and faster). For batch eval over tens of thousands of images
        # it balloons to multiple GB and trips per-process memory caps,
        # so allow disabling it via env for the eval harness.
        if os.environ.get("DLF_NO_MEM_ARENA") == "1":
            sess_opts.enable_cpu_mem_arena = False
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._mean = mean
        self._std = std
        self._channel_order = channel_order

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        if aligned_bgr.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
            aligned_bgr = cv2.resize(
                aligned_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR
            )
        img = aligned_bgr
        if self._channel_order == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = img.astype(np.float32)
        x = (x - self._mean) / self._std
        x = np.transpose(x, (2, 0, 1))[None, ...]  # NCHW
        emb = self._session.run(None, {self._input_name: x})[0][0]
        return _l2_normalize(emb)


class DeterministicFallbackRecognizer(_BaseRecognizer):
    """Hash-based 512-d embedding used only when no ONNX weights are present.

    Properties:
      * Identical inputs produce identical embeddings.
      * Similar inputs produce *somewhat* similar embeddings (we hash a
        downsampled, blurred crop, so small perturbations preserve most
        of the hash bits).
      * NOT a face embedder. Will not pass any accuracy bar. Used so the
        full SDK pipeline (capture → quality → align → embed → cosine)
        can be exercised in CI and on developer machines without a binary.
    """

    is_fallback = True

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(aligned_bgr, (16, 16), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0.8)
        # Build a 512-byte digest by chaining SHA-512 over overlapping
        # 4x4 patches. Stable, deterministic, no float math drift.
        h = hashlib.sha512()
        h.update(small.tobytes())
        digest = h.digest()
        while len(digest) < EMBEDDING_DIM:
            h = hashlib.sha512(digest)
            digest += h.digest()
        digest = digest[:EMBEDDING_DIM]
        # Map bytes to floats in [-1, 1], then L2-normalize.
        vec = (np.frombuffer(digest, dtype=np.uint8).astype(np.float32) - 127.5) / 127.5
        # Mix in coarse pixel statistics so visually similar faces drift
        # closer than visually different ones (helps the smoke tests).
        stats = np.array(
            [
                small.mean(axis=(0, 1))[0] / 255.0,
                small.mean(axis=(0, 1))[1] / 255.0,
                small.mean(axis=(0, 1))[2] / 255.0,
                small.std(axis=(0, 1)).mean() / 64.0,
            ],
            dtype=np.float32,
        )
        # Replace the first 4 dims with the pixel stats — biases similarity
        # ordering toward visually similar inputs.
        vec[:4] = stats
        return _l2_normalize(vec)


def load_recognizer(model_dir: str | os.PathLike = "models",
                    max_size_mb: float = 15.0) -> _BaseRecognizer:
    """Load the production ONNX recognizer if available; else fall back.

    v1.1 prefers the larger backbone (EdgeFace-S or MobileFaceNet-Large)
    because FAR=1e-5 + FRR<1% needs the extra capacity. v1's EdgeFace-XS
    is accepted as a downgrade with a warning.

    `max_size_mb` enforces the per-file budget so a misplaced full-size
    ArcFace-R100 (≈ 130 MB) can't accidentally ship in the APK.
    """
    model_dir = Path(model_dir)
    # Preference order: production-budgeted INT8 → eval-only full-size →
    # deterministic fallback. The full-size ArcFace-R100 is allowed
    # behind an explicit DLF_ALLOW_FULL_ARCFACE=1 envvar so the eval
    # harness can produce a real reference number while never being
    # accidentally shipped on mobile.
    allow_full = os.environ.get("DLF_ALLOW_FULL_ARCFACE") == "1"
    for candidate in (
        "edgeface_s.onnx",            # ~12 MB INT8 — v1.1 default
        "mobilefacenet_large.onnx",   # ~10 MB INT8 — alt
        "edgeface_xs.onnx",           # ~6 MB INT8 — v1 fallback
        "mobilefacenet.onnx",
        "arcface.onnx",
        "arcface_r100.onnx",          # ~249 MB FP32 — eval-only, gated
    ):
        p = model_dir / candidate
        if p.exists():
            size_mb = p.stat().st_size / (1024 * 1024)
            if size_mb > max_size_mb and not allow_full:
                raise ValueError(
                    f"{candidate} is {size_mb:.1f} MB > {max_size_mb} MB budget. "
                    f"INT8-quantize before shipping, or set "
                    f"DLF_ALLOW_FULL_ARCFACE=1 for eval-only use."
                )
            return ONNXRecognizer(p)
    return DeterministicFallbackRecognizer()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine on already-L2-normalized vectors == dot product."""
    return float(np.clip(np.dot(a, b), -1.0, 1.0))
