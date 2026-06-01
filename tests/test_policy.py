from datalake_face.policy import identify_thresholds, verify_thresholds
from datalake_face.types import IdentifyPolicy, LivenessMode, VerifyPolicy


# v1.1 thresholds — derived for FAR ≤ 1e-5 and FRR ≤ 1%. See
# src/datalake_face/policy.py docstring for the derivation.


def test_standard_thresholds_v1_1():
    t = verify_thresholds(VerifyPolicy.STANDARD)
    assert t.tau_verify == 0.46
    assert t.tau_identify == 0.52
    assert t.margin == 0.08
    assert t.pad_pass == 0.90
    assert t.pad_borderline_low == 0.65
    assert t.pad_borderline_high == 0.90
    assert t.pad_3d_pass == 0.85
    assert t.liveness_mode == LivenessMode.HYBRID
    assert t.strikes_before_lockout == 3


def test_strict_thresholds_v1_1():
    t = identify_thresholds(IdentifyPolicy.STRICT)
    assert t.tau_verify == 0.50
    assert t.tau_identify == 0.56
    assert t.margin == 0.10
    assert t.pad_pass == 0.93
    assert t.pad_3d_pass == 0.90


def test_loose_thresholds_v1_1():
    t = identify_thresholds(IdentifyPolicy.LOOSE)
    assert t.tau_verify == 0.42
    assert t.tau_identify == 0.48
    assert t.margin == 0.06
    assert t.pad_pass == 0.80
    assert t.pad_3d_pass == 0.75
    assert t.liveness_mode == LivenessMode.PASSIVE


def test_monotonic_across_profiles():
    """STRICT must be tighter than STANDARD must be tighter than LOOSE,
    along every axis. A future edit that accidentally crosses ordering
    breaks this test."""
    L = verify_thresholds(VerifyPolicy.LOOSE)
    S = verify_thresholds(VerifyPolicy.STANDARD)
    T = verify_thresholds(VerifyPolicy.STRICT)
    assert L.tau_verify < S.tau_verify < T.tau_verify
    assert L.tau_identify < S.tau_identify < T.tau_identify
    assert L.margin < S.margin < T.margin
    assert L.pad_pass < S.pad_pass < T.pad_pass
    assert L.pad_3d_pass < S.pad_3d_pass < T.pad_3d_pass
    # Lockout strikes go the other way — tighter = fewer strikes allowed.
    assert L.strikes_before_lockout > S.strikes_before_lockout > T.strikes_before_lockout


# Gallery-size-aware identification threshold (scalability of accuracy).

def test_gallery_aware_threshold_rises_with_N():
    from datalake_face.policy import identify_tau_for_gallery
    base = 0.52
    taus = [identify_tau_for_gallery(base, n) for n in (1, 100, 1000, 5000)]
    # Monotonically non-decreasing in N.
    assert taus == sorted(taus)
    # Large gallery must push the threshold well above the base.
    assert identify_tau_for_gallery(base, 5000) > 0.70


def test_gallery_aware_threshold_never_below_base():
    from datalake_face.policy import identify_tau_for_gallery
    # Small gallery: the gallery term is below the base, so base wins.
    assert identify_tau_for_gallery(0.52, 1) == 0.52


def test_impostor_threshold_matches_measured_far():
    from datalake_face.policy import impostor_threshold_for_far
    # GPD fit validated against empirical LFW impostor quantiles
    # (eval/reports/gallery_scan.json): ~0.235 @ 1e-3, ~0.305 @ 1e-4.
    assert abs(impostor_threshold_for_far(1e-3) - 0.235) < 0.03
    assert abs(impostor_threshold_for_far(1e-4) - 0.305) < 0.03
