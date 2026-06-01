import numpy as np
from eval.pad_attacks import make_print_attack, make_replay_attack

def _face():
    rng = np.random.default_rng(0)
    return (rng.integers(0, 255, (112, 112, 3))).astype(np.uint8)

def test_attacks_preserve_shape_and_change_pixels():
    f = _face()
    for fn in (make_print_attack, make_replay_attack):
        a = fn(f)
        assert a.shape == f.shape and a.dtype == np.uint8
        assert not np.array_equal(a, f)

def test_print_attack_reduces_high_frequency_energy():
    f = _face()
    def hf(x):
        g = x.mean(2).astype(np.float32)
        F = np.abs(np.fft.fftshift(np.fft.fft2(g)))
        h, w = F.shape; cy, cx = h//2, w//2; r = min(cy, cx)
        Y, X = np.ogrid[:h, :w]
        m = ((Y-cy)**2 + (X-cx)**2) > (r*0.5)**2
        return float(F[m].sum()/(F.sum()+1e-6))
    assert hf(make_print_attack(f)) < hf(f)
