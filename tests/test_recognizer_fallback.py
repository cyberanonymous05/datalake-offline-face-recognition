import numpy as np

from datalake_face.recognizer import (
    DeterministicFallbackRecognizer,
    EMBEDDING_DIM,
    cosine_similarity,
)


def test_fallback_embedding_shape_and_norm():
    r = DeterministicFallbackRecognizer()
    img = (np.random.RandomState(0).rand(112, 112, 3) * 255).astype(np.uint8)
    e = r.embed(img)
    assert e.shape == (EMBEDDING_DIM,)
    assert e.dtype == np.float32
    assert abs(np.linalg.norm(e) - 1.0) < 1e-5


def test_fallback_embedding_is_deterministic():
    r = DeterministicFallbackRecognizer()
    img = (np.random.RandomState(42).rand(112, 112, 3) * 255).astype(np.uint8)
    e1 = r.embed(img)
    e2 = r.embed(img)
    assert np.allclose(e1, e2)


def test_fallback_different_inputs_different_embeddings():
    r = DeterministicFallbackRecognizer()
    rs = np.random.RandomState(1)
    img_a = (rs.rand(112, 112, 3) * 255).astype(np.uint8)
    img_b = (rs.rand(112, 112, 3) * 255).astype(np.uint8)
    e_a = r.embed(img_a)
    e_b = r.embed(img_b)
    assert cosine_similarity(e_a, e_b) < 0.999
