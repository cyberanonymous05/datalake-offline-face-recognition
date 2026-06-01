"""
Public façade — `DatalakeFace` (v1.1).

v1.1 changes over v1:
  * Environmental preprocessing pipeline (CLAHE / gamma / deglare) runs
    on each frame before detection.
  * 3D-mask PAD pathway alongside 2D PAD. Match gates on both.
  * Tighter thresholds via the updated policy module.
  * Best-frame selection over a short rolling window instead of "first
    quality-passing frame wins".
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
from nacl.signing import VerifyKey

from ._version import __version__, MODEL_VERSION
from .audit import AuditEvent, AuditQueue
from .bundle import (
    GallerySubject,
    VerifiedBundle,
    from_gallery_bundle,
    verify_and_open_bundle,
)
from .detector import Detection, FaceDetector
from .env_preproc import preprocess_frame, select_best_frames
from .geometry import align_arcface, assess_quality
from .liveness import (
    evaluate_active_pad,
    load_2d_pad,
    load_3d_pad,
)
from .policy import identify_thresholds, identify_tau_for_gallery, verify_thresholds
from .recognizer import cosine_similarity, load_recognizer
from .store import EncryptedStore, load_or_create_identity
from .types import (
    DataInventory,
    FaceError,
    FaceFrame,
    GalleryBundle,
    IdentifyHit,
    IdentifyPolicy,
    IdentifyResult,
    LivenessMode,
    LivenessResult,
    ReasonCode,
    SecurityEvent,
    Severity,
    Template,
    VerifyPolicy,
    VerifyResult,
)


# Rolling window of recent aligned crops used by 3D PAD. v1.2 cut from
# 5 to 3 frames to land the sub-second budget; the 3D PAD motion signal
# stays stable down to 3 frames per the test suite.
_PAD3D_WINDOW = 3


class DatalakeFace:
    def __init__(
        self,
        server_pubkey: bytes,
        model_dir: str = "models",
        home: Optional[str] = None,
        allow_model_download: bool = True,
        log_warn=print,
        env_preproc: bool = False,
    ):
        if len(server_pubkey) != 32:
            raise ValueError("server_pubkey must be 32 bytes (Ed25519 public)")
        self._server_pubkey = VerifyKey(server_pubkey)
        # Off by default: the deep recognizer is illumination-invariant and
        # classical preprocessing measurably lowers accuracy on it (see
        # eval/run_lighting_robustness.py). Opt in for extreme captures.
        self._env_preproc = env_preproc
        self._identity = load_or_create_identity(Path(home) if home else None)
        self._store = EncryptedStore(self._identity, Path(home) if home else None)
        # v1.2: durable audit queue feeding the JS SyncEngine (hackathon rule §1(b)).
        self._audit = AuditQueue(self._identity, Path(home) if home else None)
        self._detector = FaceDetector(model_dir=model_dir, allow_download=allow_model_download)
        self._recognizer = load_recognizer(model_dir)
        self._pad_2d = load_2d_pad(model_dir)
        self._pad_3d = load_3d_pad(model_dir)
        if self._recognizer.is_fallback:
            log_warn(
                "[datalake_face] WARNING: deterministic-fallback recognizer in use. "
                "Drop edgeface_s.onnx (preferred for v1.1) or mobilefacenet_large.onnx "
                "into the models/ dir for production-grade accuracy."
            )
        if self._pad_2d.is_fallback:
            log_warn(
                "[datalake_face] WARNING: heuristic-fallback 2D PAD in use. "
                "Drop minifasnet_v2.onnx into models/ for production PAD."
            )
        if self._pad_3d.is_fallback:
            log_warn(
                "[datalake_face] WARNING: heuristic-fallback 3D PAD in use. "
                "Drop cdcn_tiny.onnx into models/ for production 3D-mask PAD."
            )

    # ──────────────────────────────────────────────────────────────────
    # Public — keypair / identity
    # ──────────────────────────────────────────────────────────────────

    @property
    def device_id(self) -> bytes:
        return self._identity.device_id

    @property
    def device_pubkey(self) -> bytes:
        return self._identity.x25519_privkey.public_key.encode()

    # ──────────────────────────────────────────────────────────────────
    # Internal — frame processing
    # ──────────────────────────────────────────────────────────────────

    def _process_frame(self, f: FaceFrame, preproc: bool = False):
        """Run detection + quality (and optionally env preproc) on one frame.

        v1.2: by default env preproc is OFF on per-frame processing — it
        runs only on the selected best frame in `_evaluate_window`. The
        heavy CLAHE/gamma/deglare pipeline doesn't need to run 3 times.

        Returns (detection, quality_report, aligned_crop, reasons).
        """
        pixels = f.pixels
        if preproc:
            pixels, _ = preprocess_frame(pixels)
        det = self._detector.detect_largest(pixels)
        if det is None:
            return None, None, None, [ReasonCode.NO_FACE]
        q = assess_quality(pixels, det.bbox, det.landmarks)
        if not q.ok:
            return det, q, None, q.reasons
        aligned = align_arcface(pixels, det.landmarks)
        return det, q, aligned, []

    # ──────────────────────────────────────────────────────────────────
    # Public — enroll / verify / identify / liveness
    # ──────────────────────────────────────────────────────────────────

    def enroll(
        self,
        frames: Iterable[FaceFrame],
        target_good_frames: int = 5,
    ) -> Template:
        good_embs: List[np.ndarray] = []
        good_aligned: List[np.ndarray] = []
        good_quality: List[float] = []
        all_detections: List[Detection] = []
        for f in frames:
            det, q, aligned, _reasons = self._process_frame(f)
            if det is not None:
                all_detections.append(det)
            if aligned is None:
                continue
            good_aligned.append(aligned)
            good_quality.append(q.score)
            good_embs.append(self._recognizer.embed(aligned))
            if len(good_embs) >= target_good_frames:
                break
        if len(good_embs) < target_good_frames:
            raise FaceError(
                ReasonCode.FACE_TOO_SMALL if not all_detections else ReasonCode.EXTREME_POSE,
                f"only {len(good_embs)}/{target_good_frames} quality-passing frames",
            )

        # Active liveness must pass during enrollment.
        active = evaluate_active_pad(all_detections)
        if not active.passed:
            raise FaceError(ReasonCode.PAD_FAIL, "active liveness challenge failed")

        # 3D PAD over the captured aligned sequence — must also pass on
        # enrollment because we don't want a mask-derived template ever.
        p3d = self._pad_3d.p_real(good_aligned)
        if p3d < 0.80:
            raise FaceError(ReasonCode.PAD_FAIL,
                            f"3D PAD failed during enrollment (p={p3d:.3f})")

        pooled = np.mean(np.stack(good_embs, axis=0), axis=0)
        pooled = pooled / (np.linalg.norm(pooled) + 1e-12)
        return Template(
            embedding=pooled.astype(np.float32),
            quality_score=float(np.mean(good_quality)),
            sdk_version=__version__,
            model_version=MODEL_VERSION,
            capture_meta={
                "frames_used": len(good_embs),
                "active_yaw_delta_deg": active.yaw_delta_deg,
                "active_blink_detected": active.blink_detected,
                "pad_3d_score": float(p3d),
            },
        )

    def _evaluate_window(
        self,
        frames: Iterable[FaceFrame],
    ):
        """Run frames through the env+detect+quality pipeline.

        Returns dict of intermediate signals used by verify/identify.
        """
        all_detections: List[Detection] = []
        scored_aligned = []   # (quality, aligned_crop)
        scored_dets = []      # (quality, detection)
        scored_p2d = []       # (quality, p_real_2d) computed lazily
        reasons: List[ReasonCode] = []
        for f in frames:
            det, q, aligned, frame_reasons = self._process_frame(f)
            if det is not None:
                all_detections.append(det)
            for r in frame_reasons:
                if r not in reasons:
                    reasons.append(r)
            if aligned is None:
                continue
            scored_aligned.append((q.score, aligned))
            scored_dets.append((q.score, det))

        if not scored_aligned:
            return None, all_detections, reasons

        # Best-frame selection. Keep up to _PAD3D_WINDOW frames for 3D PAD
        # and pick the top one for the recognizer.
        best_aligned = select_best_frames(scored_aligned, _PAD3D_WINDOW)
        best_quality = max(q for q, _ in scored_aligned)

        # Lighting handling: the deep recognizer (WebFace600K-trained) is
        # already illumination-invariant. eval/run_lighting_robustness.py
        # measured that classical CLAHE/gamma/deglare on top *lowers*
        # genuine similarity (0.59 -> 0.52) and balanced accuracy across
        # sun / low-light / shadow / glare — it distorts the input the
        # model was trained on. So env_preproc is OFF by default for the
        # recognition path; enable per-frame only for extreme captures.
        top_aligned = best_aligned[0]
        if self._env_preproc:
            top_aligned, _ = preprocess_frame(top_aligned)

        # 2D PAD on the top frame, 3D PAD on the window.
        p_real_2d = self._pad_2d.p_real(top_aligned)
        p_real_3d = self._pad_3d.p_real(best_aligned)
        # Recognizer embedding on the (raw) top frame.
        emb = self._recognizer.embed(top_aligned)

        return {
            "all_detections": all_detections,
            "top_aligned": top_aligned,
            "best_aligned": best_aligned,
            "emb": emb,
            "p_real_2d": float(p_real_2d),
            "p_real_3d": float(p_real_3d),
            "quality_score": float(best_quality),
            "reasons": reasons,
        }, all_detections, reasons

    def _check_pad(self, ev, th, reasons):
        """Return (passed, liveness_mode, p_real_combined). Raises nothing.

        Composite rule:
          - 2D PAD must be ≥ th.pad_pass.
          - 3D PAD must be ≥ th.pad_3d_pass.
          - Borderline 2D triggers the active challenge.
        """
        mode = LivenessMode.PASSIVE
        # Borderline → active fallback.
        if (
            th.liveness_mode == LivenessMode.HYBRID
            and th.pad_borderline_low <= ev["p_real_2d"] < th.pad_borderline_high
        ):
            active = evaluate_active_pad(ev["all_detections"])
            mode = LivenessMode.ACTIVE
            reasons.append(ReasonCode.PAD_BORDERLINE_ESCALATED)
            if not active.passed:
                return False, mode, ev["p_real_2d"]
        ok_2d = ev["p_real_2d"] >= th.pad_pass
        ok_3d = ev["p_real_3d"] >= th.pad_3d_pass
        return (ok_2d and ok_3d), mode, ev["p_real_2d"]

    def verify(
        self,
        reference: Template,
        frames: Iterable[FaceFrame],
        policy: VerifyPolicy = VerifyPolicy.STANDARD,
    ) -> VerifyResult:
        if reference.model_version != MODEL_VERSION:
            raise FaceError(
                ReasonCode.MODEL_LOAD_FAILED,
                f"template modelVersion={reference.model_version} != sdk={MODEL_VERSION}",
            )
        th = verify_thresholds(policy)
        ev, _detections, reasons = self._evaluate_window(frames)
        if ev is None:
            raise FaceError(ReasonCode.NO_FACE, "no quality-passing frame")
        pad_ok, mode, p_real = self._check_pad(ev, th, reasons)
        if not pad_ok:
            reasons.append(ReasonCode.PAD_FAIL)
            return VerifyResult(False, -1.0, mode, p_real, ev["quality_score"], reasons)
        score = cosine_similarity(ev["emb"], reference.embedding)
        if score < th.tau_verify:
            reasons.append(ReasonCode.LOW_SIMILARITY)
            return VerifyResult(False, score, mode, p_real, ev["quality_score"], reasons)
        reasons.append(ReasonCode.OK)
        return VerifyResult(True, score, mode, p_real, ev["quality_score"], reasons)

    def identify(
        self,
        bundle: GalleryBundle,
        frames: Iterable[FaceFrame],
        site_id: str,
        policy: IdentifyPolicy = IdentifyPolicy.STANDARD,
    ) -> IdentifyResult:
        th = identify_thresholds(policy)
        opened = self._open_bundle(bundle, site_id)
        try:
            ev, _, reasons = self._evaluate_window(frames)
            if ev is None:
                raise FaceError(ReasonCode.NO_FACE, "no quality-passing frame")
            pad_ok, mode, p_real = self._check_pad(ev, th, reasons)
            if not pad_ok:
                reasons.append(ReasonCode.PAD_FAIL)
                return IdentifyResult(False, [], mode, p_real,
                                      ev["quality_score"], reasons)
            scored = []
            for s in opened.subjects:
                if self._store.is_revoked(s.subject_id):
                    continue
                scored.append((s.subject_id, cosine_similarity(ev["emb"], s.embedding)))
            scored.sort(key=lambda t: t[1], reverse=True)
            top_k = [IdentifyHit(sid, score) for sid, score in scored[:5]]
            if not top_k:
                reasons.append(ReasonCode.LOW_SIMILARITY)
                return IdentifyResult(False, [], mode, p_real,
                                      ev["quality_score"], reasons)
            # Scalability of accuracy: a 1:N identify makes N impostor
            # comparisons, so raise the threshold by gallery size to hold
            # the effective FAR target. Only ever rises above the base τ.
            tau_eff = identify_tau_for_gallery(th.tau_identify, len(scored))
            top = top_k[0]
            second = top_k[1].score if len(top_k) > 1 else -1.0
            if top.score < tau_eff:
                reasons.append(ReasonCode.LOW_SIMILARITY)
                return IdentifyResult(False, top_k, mode, p_real,
                                      ev["quality_score"], reasons)
            if (top.score - second) < th.margin:
                reasons.append(ReasonCode.AMBIGUOUS_MATCH)
                return IdentifyResult(False, top_k, mode, p_real,
                                      ev["quality_score"], reasons)
            if opened.header.grace and opened.header.expires_at < int(time.time()):
                reasons.append(ReasonCode.STALE_GALLERY)
            reasons.append(ReasonCode.OK)
            return IdentifyResult(True, top_k, mode, p_real,
                                  ev["quality_score"], reasons)
        finally:
            # Wipe plaintext embeddings.
            for s in opened.subjects:
                s.embedding[:] = 0
            opened.subjects.clear()

    def liveness_only(
        self,
        frames: Iterable[FaceFrame],
        mode: LivenessMode = LivenessMode.HYBRID,
    ) -> LivenessResult:
        ev, all_detections, reasons = self._evaluate_window(frames)
        if ev is None:
            raise FaceError(ReasonCode.NO_FACE, "no face seen")
        eff_mode = mode
        if mode == LivenessMode.HYBRID and 0.65 <= ev["p_real_2d"] < 0.90:
            active = evaluate_active_pad(all_detections)
            eff_mode = LivenessMode.ACTIVE
            real = active.passed and ev["p_real_3d"] >= 0.80
        elif mode == LivenessMode.ACTIVE:
            active = evaluate_active_pad(all_detections)
            real = active.passed and ev["p_real_3d"] >= 0.80
        else:
            real = ev["p_real_2d"] >= 0.90 and ev["p_real_3d"] >= 0.85
        if not real:
            reasons.append(ReasonCode.PAD_FAIL)
        else:
            reasons.append(ReasonCode.OK)
        return LivenessResult(real=real, score=ev["p_real_2d"], mode=eff_mode,
                              reason_codes=reasons)

    # ──────────────────────────────────────────────────────────────────
    # Public — bundle ingestion / housekeeping (unchanged from v1)
    # ──────────────────────────────────────────────────────────────────

    def ingest_bundle(self, bundle: GalleryBundle, site_id: str) -> None:
        opened = self._open_bundle(bundle, site_id, persist=True)
        for s in opened.subjects:
            s.embedding[:] = 0
        opened.subjects.clear()

    def purge(self, subject_id: str) -> None:
        self._store.revoke_subject(subject_id)

    def get_data_inventory(self) -> DataInventory:
        inv = self._store.inventory()
        return DataInventory(
            cached_bundles=inv["cached_bundles"],
            subjects_cached=0,
            tamper_journal_events=inv["tamper_journal_events"],
            storage_bytes=inv["storage_bytes"],
            oldest_bundle_issued_at=inv["oldest_bundle_issued_at"],
        )

    def get_security_journal(self, consume: bool = False) -> List[SecurityEvent]:
        return self._store.read_security_journal(consume=consume)

    # ──────────────────────────────────────────────────────────────────
    # Public — audit queue (drained by the JS SyncEngine / AWS uploader)
    # ──────────────────────────────────────────────────────────────────

    def enqueue_audit_event(self, event: AuditEvent) -> None:
        """Append an audit event to the encrypted offline queue.

        The JS layer calls this after every verify/identify/liveness so
        a record of the decision is persisted even with no network. The
        `SyncEngine` later drains and purges. Idempotent on event_id.
        """
        self._audit.enqueue(event)

    def drain_audit_queue(self, batch_size: int = 50) -> List[AuditEvent]:
        """Read the oldest N events; events stay in the queue until
        `purge_audit_entries` is called with their ids. This split is what
        makes the sync at-least-once + idempotent under crash recovery."""
        return self._audit.drain(batch_size=batch_size)

    def purge_audit_entries(self, event_ids: List[str]) -> int:
        """Remove events after the server has durably committed them.
        Returns the number actually removed (callable repeatedly with
        the same ids — extra calls are no-ops)."""
        return self._audit.purge(event_ids)

    def audit_queue_size(self) -> int:
        return self._audit.size()

    # ──────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────

    def _open_bundle(
        self,
        bundle: GalleryBundle,
        site_id: str,
        persist: bool = False,
    ) -> VerifiedBundle:
        raw = from_gallery_bundle(bundle)
        hwm = self._store.get_replay_hwm(site_id)
        try:
            opened = verify_and_open_bundle(
                raw,
                server_pubkey=self._server_pubkey,
                device_id=self._identity.device_id,
                device_privkey=self._identity.x25519_privkey,
                now=int(time.time()),
                highest_seen_issued_at=hwm,
            )
        except FaceError as e:
            if e.severity == Severity.SECURITY:
                self._store.append_security_event(e.code, e.message)
            raise
        if opened.header.site_id != site_id:
            raise FaceError(
                ReasonCode.BUNDLE_DEVICE_MISMATCH,
                f"bundle siteId={opened.header.site_id} != requested {site_id}",
            )
        self._store.bump_replay_hwm(site_id, opened.header.issued_at)
        if persist:
            self._store.store_bundle(
                bundle_id=opened.header.bundle_id,
                site_id=opened.header.site_id,
                issued_at=opened.header.issued_at,
                expires_at=opened.header.expires_at,
                grace=opened.header.grace,
                raw_bundle=raw,
            )
        return opened
