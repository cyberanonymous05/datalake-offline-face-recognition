"""
DTOs and enums. These are the only types that cross the SDK boundary.

Designed to be 1:1 portable to the Dart/Kotlin/Swift/TypeScript facades
of the production SDK. Keep this file free of business logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np


# ──────────────────────────────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────────────────────────────


class Severity(str, Enum):
    RETRYABLE = "retryable"
    INFORMATIONAL = "informational"
    WARNING = "warning"
    FATAL = "fatal"
    SECURITY = "security"


class ReasonCode(str, Enum):
    # quality / framing
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    FACE_TOO_SMALL = "FACE_TOO_SMALL"
    OFF_CENTER = "OFF_CENTER"
    EXTREME_POSE = "EXTREME_POSE"
    LOW_LIGHT = "LOW_LIGHT"
    OVEREXPOSED = "OVEREXPOSED"
    BLURRY = "BLURRY"
    # liveness
    PAD_BORDERLINE_ESCALATED = "PAD_BORDERLINE_ESCALATED"
    PAD_FAIL = "PAD_FAIL"
    # matching
    LOW_SIMILARITY = "LOW_SIMILARITY"
    AMBIGUOUS_MATCH = "AMBIGUOUS_MATCH"
    # gallery / bundle
    STALE_GALLERY = "STALE_GALLERY"
    BUNDLE_EXPIRED = "BUNDLE_EXPIRED"
    BUNDLE_SIGNATURE_INVALID = "BUNDLE_SIGNATURE_INVALID"
    BUNDLE_DEVICE_MISMATCH = "BUNDLE_DEVICE_MISMATCH"
    BUNDLE_REPLAY = "BUNDLE_REPLAY"
    # runtime / model
    MODEL_LOAD_FAILED = "MODEL_LOAD_FAILED"
    RUNTIME_DELEGATE_DRIFT = "RUNTIME_DELEGATE_DRIFT"
    # ok
    OK = "OK"

    @property
    def severity(self) -> Severity:
        return _CODE_SEVERITY[self]


_CODE_SEVERITY = {
    ReasonCode.NO_FACE: Severity.RETRYABLE,
    ReasonCode.MULTIPLE_FACES: Severity.RETRYABLE,
    ReasonCode.FACE_TOO_SMALL: Severity.RETRYABLE,
    ReasonCode.OFF_CENTER: Severity.RETRYABLE,
    ReasonCode.EXTREME_POSE: Severity.RETRYABLE,
    ReasonCode.LOW_LIGHT: Severity.RETRYABLE,
    ReasonCode.OVEREXPOSED: Severity.RETRYABLE,
    ReasonCode.BLURRY: Severity.RETRYABLE,
    ReasonCode.PAD_BORDERLINE_ESCALATED: Severity.INFORMATIONAL,
    ReasonCode.PAD_FAIL: Severity.FATAL,
    ReasonCode.LOW_SIMILARITY: Severity.FATAL,
    ReasonCode.AMBIGUOUS_MATCH: Severity.FATAL,
    ReasonCode.STALE_GALLERY: Severity.WARNING,
    ReasonCode.BUNDLE_EXPIRED: Severity.SECURITY,
    ReasonCode.BUNDLE_SIGNATURE_INVALID: Severity.SECURITY,
    ReasonCode.BUNDLE_DEVICE_MISMATCH: Severity.SECURITY,
    ReasonCode.BUNDLE_REPLAY: Severity.SECURITY,
    ReasonCode.MODEL_LOAD_FAILED: Severity.FATAL,
    ReasonCode.RUNTIME_DELEGATE_DRIFT: Severity.WARNING,
    ReasonCode.OK: Severity.INFORMATIONAL,
}


class LivenessMode(str, Enum):
    PASSIVE = "passive"
    ACTIVE = "active"
    HYBRID = "hybrid"


class VerifyPolicy(str, Enum):
    STANDARD = "standard"
    STRICT = "strict"
    LOOSE = "loose"


class IdentifyPolicy(str, Enum):
    STANDARD = "standard"
    STRICT = "strict"
    LOOSE = "loose"


# ──────────────────────────────────────────────────────────────────────
# Frames & templates
# ──────────────────────────────────────────────────────────────────────


@dataclass
class FaceFrame:
    """A single camera frame passed across the SDK boundary.

    pixels: HxWx3 uint8, BGR ordering (OpenCV convention; the production
            SDK normalizes YUV→BGR before invoking the pipeline).
    """
    pixels: np.ndarray
    timestamp_ms: int = 0
    rotation: int = 0  # 0/90/180/270, applied before pipeline

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])


@dataclass
class Template:
    """A person's enrolled face template.

    embedding: float32 512-d, L2-normalized.
    """
    embedding: np.ndarray
    quality_score: float
    sdk_version: str
    model_version: int
    capture_meta: dict = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────
# Results
# ──────────────────────────────────────────────────────────────────────


@dataclass
class VerifyResult:
    match: bool
    score: float
    liveness_mode: LivenessMode
    liveness_score: float
    quality_score: float
    reason_codes: List[ReasonCode] = field(default_factory=list)


@dataclass
class IdentifyHit:
    subject_id: str
    score: float


@dataclass
class IdentifyResult:
    match: bool
    top_k: List[IdentifyHit]
    liveness_mode: LivenessMode
    liveness_score: float
    quality_score: float
    reason_codes: List[ReasonCode] = field(default_factory=list)


@dataclass
class LivenessResult:
    real: bool
    score: float
    mode: LivenessMode
    reason_codes: List[ReasonCode] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────
# Gallery bundle (opaque to host)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class GalleryBundle:
    """Opaque blob from the Datalake server. The SDK is the only consumer."""
    raw: bytes


# ──────────────────────────────────────────────────────────────────────
# Inventory & telemetry
# ──────────────────────────────────────────────────────────────────────


@dataclass
class DataInventory:
    cached_bundles: int
    subjects_cached: int
    tamper_journal_events: int
    storage_bytes: int
    oldest_bundle_issued_at: Optional[int]


@dataclass
class SecurityEvent:
    timestamp_ms: int
    code: ReasonCode
    detail: str


# ──────────────────────────────────────────────────────────────────────
# Errors
# ──────────────────────────────────────────────────────────────────────


class FaceError(Exception):
    def __init__(self, code: ReasonCode, message: str = ""):
        self.code = code
        self.severity = code.severity
        self.message = message or code.value
        super().__init__(f"[{code.value}/{self.severity.value}] {self.message}")
