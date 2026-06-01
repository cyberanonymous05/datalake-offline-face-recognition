"""
datalake_face — offline face recognition + liveness SDK (Python reference impl).

This package is the algorithmic and contract-level reference for the
production C++ core. Public API surface mirrors the spec exactly so the
cross-platform mobile port is a mechanical translation.

Public types:
    Template, FaceFrame, VerifyResult, IdentifyResult, LivenessResult,
    GalleryBundle, DataInventory, SecurityEvent, FaceError, ReasonCode

Public façade:
    DatalakeFace
"""

from ._version import __version__, MODEL_VERSION
from .types import (
    FaceFrame,
    Template,
    VerifyResult,
    IdentifyResult,
    IdentifyHit,
    LivenessResult,
    GalleryBundle,
    DataInventory,
    SecurityEvent,
    FaceError,
    ReasonCode,
    Severity,
    LivenessMode,
    VerifyPolicy,
    IdentifyPolicy,
)
from .api import DatalakeFace
from .audit import AuditEvent, HttpsUploader, SyncResult, new_event_id, quantize_score

__all__ = [
    "DatalakeFace",
    "AuditEvent",
    "HttpsUploader",
    "SyncResult",
    "new_event_id",
    "quantize_score",
    "FaceFrame",
    "Template",
    "VerifyResult",
    "IdentifyResult",
    "IdentifyHit",
    "LivenessResult",
    "GalleryBundle",
    "DataInventory",
    "SecurityEvent",
    "FaceError",
    "ReasonCode",
    "Severity",
    "LivenessMode",
    "VerifyPolicy",
    "IdentifyPolicy",
]

