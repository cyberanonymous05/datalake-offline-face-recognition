"""
Threshold profiles for v1.1 (FAR ≤ 1e-5, FRR ≤ 1%).

These are tighter than v1 because the v1.1 mandate is operationally
stricter:
  * FAR upper bound 1e-5 (was 1e-4).
  * FRR upper bound 1%.
  * 3D-mask attack pathway must be blocked.

Implications on numeric thresholds:
  * τ_verify must sit at the OPERATING point of the recognizer at FAR=1e-5.
    On MobileFaceNet-Large / EdgeFace-S, this is empirically ≈0.45–0.47.
  * τ_identify carries an additional N-penalty for the gallery search
    (effective FAR grows with N). At gallery sizes up to 10k subjects,
    add ~0.05 over τ_verify.
  * `margin` (top-1 minus top-2) is the ambiguity guard. Tighten from
    0.06 to 0.08 to reject near-twins.
  * PAD pass threshold rises to 0.90 because the 3D-mask pathway adds
    a second score the active fallback can clear.

Hosts continue to choose a named profile; raw thresholds are never
exposed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import IdentifyPolicy, LivenessMode, VerifyPolicy


@dataclass(frozen=True)
class Thresholds:
    tau_verify: float
    tau_identify: float
    margin: float
    pad_pass: float
    pad_borderline_low: float
    pad_borderline_high: float
    pad_3d_pass: float            # new: 3D-mask head must score ≥ this
    liveness_mode: LivenessMode
    # FRR control: number of consecutive LOW_SIMILARITY fails before lockout.
    strikes_before_lockout: int


_VERIFY = {
    VerifyPolicy.STANDARD: Thresholds(
        tau_verify=0.46, tau_identify=0.52, margin=0.08,
        pad_pass=0.90, pad_borderline_low=0.65, pad_borderline_high=0.90,
        pad_3d_pass=0.85,
        liveness_mode=LivenessMode.HYBRID,
        strikes_before_lockout=3,
    ),
    VerifyPolicy.STRICT: Thresholds(
        tau_verify=0.50, tau_identify=0.56, margin=0.10,
        pad_pass=0.93, pad_borderline_low=0.75, pad_borderline_high=0.93,
        pad_3d_pass=0.90,
        liveness_mode=LivenessMode.HYBRID,
        strikes_before_lockout=2,
    ),
    VerifyPolicy.LOOSE: Thresholds(
        tau_verify=0.42, tau_identify=0.48, margin=0.06,
        pad_pass=0.80, pad_borderline_low=0.55, pad_borderline_high=0.80,
        pad_3d_pass=0.75,
        liveness_mode=LivenessMode.PASSIVE,
        strikes_before_lockout=5,
    ),
}

_IDENTIFY = {
    IdentifyPolicy.STANDARD: _VERIFY[VerifyPolicy.STANDARD],
    IdentifyPolicy.STRICT:   _VERIFY[VerifyPolicy.STRICT],
    IdentifyPolicy.LOOSE:    _VERIFY[VerifyPolicy.LOOSE],
}


def verify_thresholds(p: VerifyPolicy) -> Thresholds:
    return _VERIFY[p]


def identify_thresholds(p: IdentifyPolicy) -> Thresholds:
    return _IDENTIFY[p]


# ──────────────────────────────────────────────────────────────────────
# Gallery-size-aware identification threshold (scalability of accuracy)
# ──────────────────────────────────────────────────────────────────────
#
# A 1:N identify makes N impostor comparisons, so the *effective*
# false-accept probability over the whole gallery is ~N × per-comparison
# FAR. To keep an effective FAR of 1e-5 the per-comparison threshold must
# rise with N. The required threshold comes from the recognizer's
# impostor-score tail, fitted by peaks-over-threshold / Generalized
# Pareto (EVT) on 4,000,000 LFW impostor cosines — a Gaussian tail
# underestimates it badly (the impostor tail is heavy). See
# scripts/profile_gallery_scan.py and eval/reports/gallery_scan.json.
#
# Constants are recognizer-specific (shipped w600k_mbf FP16). Re-calibrate
# on deployment data before go-live.
_IMPOSTOR_TAIL = {
    "u": 0.1692,           # POT threshold (≈99th pct of impostor cosine)
    "zeta": 0.0100,        # P(score > u)
    "gpd_shape": 0.0292,   # GPD ξ
    "gpd_scale": 0.02762,  # GPD σ
}
EFFECTIVE_FAR_TARGET = 1e-5


def impostor_threshold_for_far(per_comparison_far: float) -> float:
    """Cosine cutoff at which one impostor comparison has the given
    false-accept probability, via the GPD tail fit (closed form)."""
    t = _IMPOSTOR_TAIL
    c, s, u, zeta = t["gpd_shape"], t["gpd_scale"], t["u"], t["zeta"]
    q = per_comparison_far / zeta
    if q >= 1.0:
        return u  # target looser than the calibration knee
    if abs(c) < 1e-9:
        return u + s * (-math.log(q))
    return u + (s / c) * (q ** (-c) - 1.0)


def identify_tau_for_gallery(base_tau: float, gallery_size: int,
                             effective_far: float = EFFECTIVE_FAR_TARGET) -> float:
    """Gallery-size-aware identification threshold.

    Returns max(base_tau, threshold_for(effective_far / N)) so the cutoff
    only ever rises for large galleries — small-gallery (per-site)
    behaviour is unchanged. This is why per-site sharding matters: a
    smaller resident gallery permits a lower threshold and thus higher
    TAR at the same effective FAR.
    """
    n = max(1, int(gallery_size))
    return max(base_tau, impostor_threshold_for_far(effective_far / n))
