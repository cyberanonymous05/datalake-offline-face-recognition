"""Operating-point robustness: multi-frame fusion + adaptive score
normalization (symmetric s-norm). Standard face-recognition techniques
used to make a single global cosine threshold behave across cohorts whose
score scale differs (e.g. a demographic with more pose/lighting variance).
No retraining; operates on embeddings the recognizer already produces."""
from __future__ import annotations
import numpy as np


def fuse_template(embs: np.ndarray) -> np.ndarray:
    """Pool K (K>=1) L2-normalized embeddings into one template: mean then
    renormalize. This is the SDK's enrolment mode (multi-frame)."""
    arr = np.asarray(embs, dtype=np.float32)
    m = arr.reshape(-1, arr.shape[-1]).mean(axis=0)
    return (m / (np.linalg.norm(m) + 1e-12)).astype(np.float32)


def cohort_stats(embs: np.ndarray, cohort: np.ndarray):
    """Per-row mean/std of cosine between each row of `embs` (M,D) and the
    impostor `cohort` (C,D). Rows are assumed L2-normalized, so cosine == dot."""
    S = np.asarray(embs, dtype=np.float32) @ np.asarray(cohort, dtype=np.float32).T
    return S.mean(axis=1), S.std(axis=1) + 1e-6


def snorm(s: float, mu_a: float, sd_a: float, mu_b: float, sd_b: float) -> float:
    """Symmetric s-norm of a raw cosine `s` for pair (a,b) given each side's
    impostor-cohort mean/std."""
    return 0.5 * ((s - mu_a) / sd_a + (s - mu_b) / sd_b)
