import numpy as np
from datalake_face.calibration import fuse_template, cohort_stats, snorm

def _unit(x): return (x / (np.linalg.norm(x) + 1e-12)).astype(np.float32)

def test_fuse_of_identical_is_identity():
    e = _unit(np.random.default_rng(0).standard_normal(512).astype(np.float32))
    fused = fuse_template(np.stack([e, e, e]))
    assert np.allclose(fused, e, atol=1e-5)
    assert abs(np.linalg.norm(fused) - 1.0) < 1e-5

def test_fusion_tightens_a_noisy_cluster():
    rng = np.random.default_rng(1)
    base = _unit(rng.standard_normal(512).astype(np.float32))
    frames = [_unit(base + 0.25 * rng.standard_normal(512).astype(np.float32)) for _ in range(5)]
    fused = fuse_template(np.stack(frames))
    single = float(np.mean([np.dot(f, base) for f in frames]))
    assert float(np.dot(fused, base)) > single

def test_cohort_stats_shapes_and_snorm_lifts_high_raw_low_cohort():
    rng = np.random.default_rng(2)
    cohort = np.stack([_unit(r) for r in rng.standard_normal((200, 512)).astype(np.float32)])
    a = _unit(rng.standard_normal(512).astype(np.float32))
    mu, sd = cohort_stats(np.stack([a]), cohort)
    assert mu.shape == (1,) and sd.shape == (1,)
    z = snorm(0.55, mu[0], sd[0], mu[0], sd[0])
    assert z > 0
