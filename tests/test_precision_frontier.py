"""Unit tests for the precision-frontier metric helpers.

These exercise the math (best-threshold accuracy, EER, cosine drift) on tiny
synthetic embeddings only — no ONNX models, no LFW images, no detector. The
end-to-end measured numbers live in eval/reports/precision_frontier.json.
"""

import sys
from pathlib import Path

import numpy as np

# The helpers live in the eval harness, not the package; import by path.
ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

import run_precision_frontier as pf  # noqa: E402


def _unit_rows(x):
    n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return (x / n).astype(np.float32)


# --------------------------------------------------------------------------
# best_threshold_accuracy
# --------------------------------------------------------------------------
def test_perfectly_separable_gives_accuracy_one():
    # All genuine scores strictly above all impostor scores -> a threshold
    # between the clusters classifies everything correctly.
    gen = np.array([0.80, 0.85, 0.90, 0.95])
    imp = np.array([0.05, 0.10, 0.15, 0.20])
    acc, thr = pf.best_threshold_accuracy(gen, imp)
    assert acc == 1.0
    assert 0.20 <= thr <= 0.80


def test_overlapping_distributions_below_one_but_reasonable():
    rng = np.random.default_rng(0)
    gen = np.clip(rng.normal(0.6, 0.1, 500), -1, 1)
    imp = np.clip(rng.normal(0.1, 0.1, 500), -1, 1)
    acc, thr = pf.best_threshold_accuracy(gen, imp)
    # Well-separated normals: high but not perfect.
    assert 0.95 < acc < 1.0
    assert 0.1 < thr < 0.6


def test_accuracy_is_balanced_weighted_by_pair_counts():
    # 3 genuine all accepted at thr=0.5, 1 impostor rejected -> 4/4 = 1.0.
    gen = np.array([0.6, 0.7, 0.8])
    imp = np.array([0.1])
    acc, _ = pf.best_threshold_accuracy(gen, imp)
    assert acc == 1.0


# --------------------------------------------------------------------------
# equal_error_rate
# --------------------------------------------------------------------------
def test_eer_zero_when_separable():
    gen = np.array([0.80, 0.85, 0.90, 0.95])
    imp = np.array([0.05, 0.10, 0.15, 0.20])
    eer = pf.equal_error_rate(gen, imp)
    assert eer < 1e-6


def test_eer_half_when_identical_distributions():
    # Genuine and impostor drawn from the same distribution -> no threshold
    # separates them; FAR and FRR cross near 0.5.
    rng = np.random.default_rng(1)
    s = rng.normal(0.3, 0.1, 2000)
    gen = s.copy()
    imp = rng.normal(0.3, 0.1, 2000)
    eer = pf.equal_error_rate(gen, imp)
    assert 0.4 < eer < 0.6


# --------------------------------------------------------------------------
# cosine_drift
# --------------------------------------------------------------------------
def test_drift_zero_against_self():
    rng = np.random.default_rng(2)
    E = _unit_rows(rng.standard_normal((10, 8)).astype(np.float32))
    d = pf.cosine_drift(E, E)
    assert abs(d) < 1e-7


def test_drift_positive_for_perturbed_rows():
    rng = np.random.default_rng(3)
    ref = _unit_rows(rng.standard_normal((20, 8)).astype(np.float32))
    noisy = _unit_rows(ref + 0.1 * rng.standard_normal((20, 8)).astype(np.float32))
    d = pf.cosine_drift(noisy, ref)
    assert d > 0.0
    # Small perturbation -> small-ish drift, and strictly less than 1.
    assert d < 0.5


def test_drift_orthogonal_rows_is_one():
    # Each model row orthogonal to its reference row -> per-row cos 0 -> drift 1.
    ref = np.zeros((4, 4), dtype=np.float32)
    ref[:, 0] = 1.0
    model = np.zeros((4, 4), dtype=np.float32)
    model[:, 1] = 1.0
    d = pf.cosine_drift(model, ref)
    assert abs(d - 1.0) < 1e-7


def test_drift_anti_aligned_rows_is_two():
    ref = np.zeros((3, 4), dtype=np.float32)
    ref[:, 0] = 1.0
    model = -ref
    d = pf.cosine_drift(model, ref)
    assert abs(d - 2.0) < 1e-7
