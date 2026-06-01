"""Unit tests for the controlled-PAD metric helpers.

These exercise the math (AUC via the rank statistic, EER, APCER@BPCER) on tiny
synthetic score arrays only — no PAD model, no LFW images, no detector. The
end-to-end measured numbers live in eval/reports/pad_eval.json.

Convention under test: p_real is HIGHER for bona-fide. Bona-fide is the
positive class, attacks the negative class; a sample is accepted when
p_real >= tau.
"""

import sys
from pathlib import Path

import numpy as np

# The helpers live in the eval harness, not the package; import by path
# (matches tests/test_precision_frontier.py).
ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

import run_pad_eval as pe  # noqa: E402


# --------------------------------------------------------------------------
# auc_score  (P(pos > neg) via the rank / U statistic)
# --------------------------------------------------------------------------
def test_auc_perfectly_separated_is_one():
    # Every bona-fide score strictly above every attack score.
    pos = np.array([0.80, 0.85, 0.90, 0.95])
    neg = np.array([0.05, 0.10, 0.15, 0.20])
    assert pe.auc_score(pos, neg) == 1.0


def test_auc_reversed_is_zero():
    # Attacks score strictly higher than bona-fide -> AUC 0 (anti-discriminative).
    pos = np.array([0.05, 0.10, 0.15, 0.20])
    neg = np.array([0.80, 0.85, 0.90, 0.95])
    assert pe.auc_score(pos, neg) == 0.0


def test_auc_identical_distributions_is_half():
    # Full overlap (all ties) -> AUC exactly 0.5 via average-rank tie handling.
    x = np.array([0.40, 0.50, 0.60, 0.70])
    assert pe.auc_score(x, x.copy()) == 0.5


def test_auc_partial_ties_count_as_half():
    # pos = {1, 2}, neg = {2, 3}. Pairs (pos,neg):
    #   (1,2) pos<neg -> 0 ; (1,3) -> 0 ; (2,2) tie -> 0.5 ; (2,3) -> 0
    # => AUC = 0.5 / 4 = 0.125
    pos = np.array([1.0, 2.0])
    neg = np.array([2.0, 3.0])
    assert pe.auc_score(pos, neg) == 0.125


def test_auc_matches_bruteforce_on_random_data():
    rng = np.random.default_rng(0)
    pos = rng.normal(0.6, 0.2, size=37)
    neg = rng.normal(0.4, 0.25, size=29)
    # O(n^2) reference with explicit tie handling.
    wins = 0.0
    for a in pos:
        for b in neg:
            if a > b:
                wins += 1.0
            elif a == b:
                wins += 0.5
    brute = wins / (len(pos) * len(neg))
    assert abs(pe.auc_score(pos, neg) - brute) < 1e-12


def test_auc_overlapping_is_between_half_and_one():
    pos = np.array([0.40, 0.50, 0.60, 0.70, 0.80])
    neg = np.array([0.30, 0.45, 0.55, 0.65, 0.90])
    auc = pe.auc_score(pos, neg)
    assert 0.5 < auc < 1.0


# --------------------------------------------------------------------------
# eer_score
# --------------------------------------------------------------------------
def test_eer_perfectly_separated_is_zero():
    pos = np.array([0.80, 0.85, 0.90, 0.95])
    neg = np.array([0.05, 0.10, 0.15, 0.20])
    assert pe.eer_score(pos, neg) == 0.0


def test_eer_identical_distributions_near_half():
    x = np.array([0.30, 0.40, 0.50, 0.60, 0.70])
    eer = pe.eer_score(x, x.copy())
    assert 0.4 <= eer <= 0.6


def test_eer_overlap_between_zero_and_half():
    pos = np.array([0.45, 0.55, 0.65, 0.75, 0.85])
    neg = np.array([0.15, 0.35, 0.50, 0.60, 0.70])
    eer = pe.eer_score(pos, neg)
    assert 0.0 < eer < 0.5


# --------------------------------------------------------------------------
# apcer_at_bpcer  (attack accept rate at the BPCER operating point)
# --------------------------------------------------------------------------
def test_apcer_perfectly_separated_is_zero():
    # A threshold can reject ~1% of bona-fide while accepting NO attacks.
    pos = np.linspace(0.60, 0.99, 200)
    neg = np.linspace(0.01, 0.40, 200)
    assert pe.apcer_at_bpcer(pos, neg, 0.01) == 0.0


def test_apcer_all_attacks_above_threshold_is_one():
    # Attacks all score higher than every bona-fide -> at any bona-fide
    # quantile threshold, all attacks are accepted -> APCER == 1.0.
    pos = np.linspace(0.01, 0.40, 100)
    neg = np.linspace(0.60, 0.99, 100)
    assert pe.apcer_at_bpcer(pos, neg, 0.01) == 1.0


def test_apcer_threshold_is_lower_quantile_of_bonafide():
    # tau = 1%-quantile (lower) of bona-fide. With pos = 0..99, the lower 1%
    # quantile is 0 (index 0 of 100 sorted values). Attacks at/above 0 are all
    # accepted; attacks below 0 are rejected. Put half the attacks below 0.
    pos = np.arange(0.0, 100.0)            # 0..99
    neg = np.array([-5.0, -3.0, 1.0, 50.0])  # two below tau(=0), two at/above
    apcer = pe.apcer_at_bpcer(pos, neg, 0.01)
    assert apcer == 0.5


def test_apcer_overlap_is_a_fraction():
    rng = np.random.default_rng(3)
    pos = rng.normal(0.6, 0.15, size=500)
    neg = rng.normal(0.45, 0.2, size=500)
    apcer = pe.apcer_at_bpcer(pos, neg, 0.01)
    assert 0.0 <= apcer <= 1.0


# --------------------------------------------------------------------------
# twod_block aggregator
# --------------------------------------------------------------------------
def test_twod_block_keys_and_rounding():
    pos = np.array([0.80, 0.85, 0.90, 0.95])
    neg = np.array([0.05, 0.10, 0.15, 0.20])
    block = pe.twod_block(pos, neg)
    assert set(block) == {"auc", "eer", "apcer_at_bpcer_1pct"}
    assert block["auc"] == 1.0
    assert block["eer"] == 0.0
    assert block["apcer_at_bpcer_1pct"] == 0.0
    # values are rounded to 4 dp
    for v in block.values():
        assert round(v, 4) == v
