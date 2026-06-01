"""Unit tests for the Indian-demographic calibration eval pipeline.

These exercise the importable variant/builder functions of
``eval/run_indian_calibrated.py`` on a tiny SYNTHETIC (E, L) — the real
Bollywood dataset is never loaded here. We check that:

  * the pairing/fusion/s-norm helpers run and produce sane shapes,
  * fusion + s-norm at a loose FAR is no worse than single-image raw cosine
    on a cleanly-separable synthetic set (the whole point of fusion: pooling
    frames tightens the genuine cluster),
  * the _scores_summary report carries the new multi-FAR `tar` dict with
    boolean `resolvable` flags + honest distinct-impostor counts, and the
    fusion impostor pairs are all DISTINCT cross-identity pairs (no
    with-replacement duplication).
"""
import importlib.util
from pathlib import Path

import numpy as np

# Load the eval script (eval/ is not a package) by file path.
_HERE = Path(__file__).resolve().parent
_RIC_PATH = _HERE.parent / "eval" / "run_indian_calibrated.py"
_spec = importlib.util.spec_from_file_location("run_indian_calibrated", _RIC_PATH)
ric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ric)


def _unit(x):
    return (x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)


def _synthetic(n_ids=6, per_id=4, dim=32, spread=0.12, seed=0):
    """n_ids identities, each a tight unit-norm cluster around a random
    direction; per_id frames per identity. Genuine pairs cluster, impostor
    pairs do not — a clean, separable toy problem."""
    rng = np.random.default_rng(seed)
    E, L = [], []
    for lab in range(n_ids):
        center = _unit(rng.standard_normal(dim).astype(np.float32))
        for _ in range(per_id):
            v = center + spread * rng.standard_normal(dim).astype(np.float32)
            E.append(_unit(v))
            L.append(lab)
    return np.stack(E).astype(np.float32), np.asarray(L, dtype=np.int32)


def _tar_at_loose_far(gen, imp, far=0.2):
    imp_desc = np.sort(imp)[::-1]
    tar, _thr, _approx = ric.tar_at_far(gen, imp_desc, far)
    return tar


def test_helpers_run_and_shapes():
    E, L = _synthetic()
    rng = np.random.default_rng(ric.SEED)
    (g_a, g_b), (i_a, i_b) = ric.build_baseline_pairs(
        L, rng, allowed=None, max_genuine=50, n_impostor=200)
    assert len(g_a) == len(g_b) > 0
    assert len(i_a) == len(i_b) > 0
    # impostor pairs must be cross-identity
    assert np.all(L[i_a] != L[i_b])
    gen = ric.cos(E, g_a, g_b)
    imp = ric.cos(E, i_a, i_b)
    assert gen.shape == (len(g_a),)
    assert imp.shape == (len(i_a),)


def test_cohort_selection_is_disjoint_and_stable():
    E, L = _synthetic(n_ids=6)
    cohort_ids, test_ids = ric.select_cohort_ids(L, n_cohort=2)
    assert len(cohort_ids) == 2
    assert cohort_ids.isdisjoint(test_ids)
    assert cohort_ids | test_ids == set(int(x) for x in np.unique(L))
    # SEED-stable: same call -> same split
    again_cohort, _ = ric.select_cohort_ids(L, n_cohort=2)
    assert cohort_ids == again_cohort


def test_fusion_protocol_builds_templates_and_pairs():
    E, L = _synthetic(n_ids=6, per_id=4)
    rng = np.random.default_rng(ric.SEED)
    _c, test_ids = ric.select_cohort_ids(L, n_cohort=2)
    tmpl, probes, pl, tl, (g_t, g_p), (i_t, i_p) = ric.build_fusion_protocol(
        E, L, k=3, rng=rng, allowed=test_ids, max_genuine=50, n_impostor=200)
    # one template per usable test id; each fused template is unit-norm
    assert len(tmpl) == len(test_ids)
    assert np.allclose(np.linalg.norm(tmpl, axis=1), 1.0, atol=1e-4)
    # genuine: template & probe share label; impostor: they don't
    assert np.all(tl[g_t] == pl[g_p])
    assert np.all(tl[i_t] != pl[i_p])
    # impostor pairs must be ALL DISTINCT cross-id (template, probe) pairs:
    # no with-replacement duplication, and exactly the label-mismatch count.
    n_pairs = len(i_t)
    assert ric._n_distinct_pairs(i_t, i_p) == n_pairs           # no duplicates
    expected = int((tl[:, None] != pl[None, :]).sum())
    assert n_pairs == expected                                   # every cross-id pair


def test_snorm_runs_on_synthetic():
    E, L = _synthetic()
    cohort_ids, test_ids = ric.select_cohort_ids(L, n_cohort=2)
    # call the builder + s-norm path directly with small impostor count
    E_cohort = E[np.isin(L, list(cohort_ids))]
    rng = np.random.default_rng(ric.SEED)
    (g_a, g_b), (i_a, i_b) = ric.build_baseline_pairs(
        L, rng, allowed=test_ids, max_genuine=50, n_impostor=200)
    mu, sd = ric.cohort_stats(E, E_cohort)
    assert mu.shape == (len(E),) and sd.shape == (len(E),)
    assert np.all(sd > 0)
    g_raw = ric.cos(E, g_a, g_b)
    gen = np.array([ric.snorm(s, mu[a], sd[a], mu[b], sd[b])
                    for s, a, b in zip(g_raw, g_a, g_b)])
    assert gen.shape == (len(g_a),)
    assert np.all(np.isfinite(gen))


def test_fusion_snorm_tar_geq_single_image_at_loose_far():
    """On a clean synthetic set, 3-frame fusion + s-norm should be at least
    as good as single-image raw cosine at a loose FAR (fusion tightens the
    genuine cluster; s-norm should not undo that)."""
    E, L = _synthetic(n_ids=6, per_id=5, spread=0.18, seed=3)
    cohort_ids, test_ids = ric.select_cohort_ids(L, n_cohort=2)
    E_cohort = E[np.isin(L, list(cohort_ids))]

    # single-image raw cosine (restricted to test ids for a fair comparison)
    rng = np.random.default_rng(ric.SEED)
    (g_a, g_b), (i_a, i_b) = ric.build_baseline_pairs(
        L, rng, allowed=test_ids, max_genuine=50, n_impostor=300)
    si_gen = ric.cos(E, g_a, g_b)
    si_imp = ric.cos(E, i_a, i_b)
    si_tar = _tar_at_loose_far(si_gen, si_imp, far=0.2)

    # fusion(k=3) + s-norm
    rng2 = np.random.default_rng(ric.SEED)
    tmpl, probes, pl, tl, (g_t, g_p), (i_t, i_p) = ric.build_fusion_protocol(
        E, L, k=3, rng=rng2, allowed=test_ids, max_genuine=50, n_impostor=300)
    mu_t, sd_t = ric.cohort_stats(tmpl, E_cohort)
    mu_p, sd_p = ric.cohort_stats(probes, E_cohort)
    g_raw = ric.cos2(tmpl, g_t, probes, g_p)
    i_raw = ric.cos2(tmpl, i_t, probes, i_p)
    fs_gen = np.array([ric.snorm(s, mu_t[t], sd_t[t], mu_p[p], sd_p[p])
                       for s, t, p in zip(g_raw, g_t, g_p)])
    fs_imp = np.array([ric.snorm(s, mu_t[t], sd_t[t], mu_p[p], sd_p[p])
                       for s, t, p in zip(i_raw, i_t, i_p)])
    fs_tar = _tar_at_loose_far(fs_gen, fs_imp, far=0.2)

    assert si_tar is not None and fs_tar is not None
    assert fs_tar >= si_tar


def test_scores_summary_multifar_schema_and_resolvability():
    """_scores_summary must report a per-FAR `tar` dict with boolean
    `resolvable` flags, honest distinct counts, and a far_floor. The
    resolvable gate is round(far * n_distinct) >= 10."""
    gen = np.linspace(0.6, 0.9, 50)
    imp = np.linspace(0.0, 0.5, 5000)
    # 4990 distinct impostor pairs declared (synthetic), so:
    #   1e-3 -> round(5)  = 5  -> NOT resolvable
    #   1e-2 path is not reported, but check the formula via 1e-3/1e-4/1e-5
    summ = ric._scores_summary(gen, imp, n_impostor_distinct=4990)
    assert set(summ["tar"].keys()) == {"1e-3", "1e-4", "1e-5"}
    for key, entry in summ["tar"].items():
        assert set(entry.keys()) == {"value", "thr", "resolvable"}
        assert isinstance(entry["resolvable"], bool)
        # value/thr are float or None
        assert entry["value"] is None or isinstance(entry["value"], float)
    # honest counts + far floor
    assert summ["n_impostor"] == 5000
    assert summ["n_impostor_distinct"] == 4990
    assert abs(summ["far_floor"] - 1.0 / 4990) < 1e-12
    # resolvability arithmetic: 1e-3 over 4990 distinct -> round(4.99)=5 < 10
    assert summ["tar"]["1e-3"]["resolvable"] is False
    # back-compat headline key mirrors tar["1e-5"]["value"]
    assert summ["tar_at_far_1e-5"] == summ["tar"]["1e-5"]["value"]


def test_fusion_distinct_impostors_and_resolvable_flags_are_bools():
    """Fusion variant report: impostor count == distinct cross-id pairs (no
    duplication), every FAR carries a boolean resolvable flag, and on a clean
    synthetic set fusion's TAR value at the loosest reported FAR is >= the
    single_image value (fusion tightens the genuine cluster)."""
    # Bigger synthetic so 1e-3 is resolvable on the single_image pool and the
    # fusion impostor pool has a few hundred distinct pairs.
    E, L = _synthetic(n_ids=14, per_id=6, spread=0.16, seed=5)
    _c, test_ids = ric.select_cohort_ids(L, n_cohort=3)

    fk3 = ric.variant_fusion(E, L, 3, test_ids)
    si = ric.variant_single_image(E, L)

    # All reported FARs carry boolean resolvable flags on both variants.
    for r in (fk3, si):
        for key in ("1e-3", "1e-4", "1e-5"):
            assert isinstance(r["tar"][key]["resolvable"], bool)

    # Fusion impostors are all distinct: n_impostor == n_impostor_distinct,
    # and that equals the actual count produced by the builder.
    assert fk3["n_impostor"] == fk3["n_impostor_distinct"]
    rng = np.random.default_rng(ric.SEED)
    _t, _p, pl, tl, _g, (i_t, _ip) = ric.build_fusion_protocol(
        E, L, k=3, rng=rng, allowed=test_ids)
    assert fk3["n_impostor"] == len(i_t)
    assert fk3["n_impostor"] == int((tl[:, None] != pl[None, :]).sum())

    # single_image with-replacement: distinct <= total (and reported honestly).
    assert si["n_impostor_distinct"] <= si["n_impostor"]

    # At the loosest reported FAR, fusion's TAR value is no worse than
    # single_image's (value is computed regardless of resolvability).
    f_val = fk3["tar"]["1e-3"]["value"]
    s_val = si["tar"]["1e-3"]["value"]
    if f_val is not None and s_val is not None:
        assert f_val >= s_val
