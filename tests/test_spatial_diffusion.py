"""An explicit dense graph provides an independent small-array oracle."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_diffusion import refine


def dense_oracle(score, guide, mode, radius, alpha, steps, sigma):
    _, w = score.shape
    matrix = np.zeros((score.size, score.size), dtype=np.float64)
    for i in range(score.size):
        y, x = divmod(i, w)
        for j in range(score.size):
            yy, xx = divmod(j, w)
            if max(abs(yy-y), abs(xx-x)) <= radius:
                distance = np.square(guide[y, x].astype(np.float64)-guide[yy, xx].astype(np.float64)).sum()
                matrix[i, j] = 1 if mode == "uniform" else 1/(1+distance/sigma**2)
    matrix /= matrix.sum(axis=1, keepdims=True)
    original = score.astype(np.float64).ravel()
    current = original.copy()
    for _ in range(steps):
        current = (1-alpha)*original+alpha*(matrix@current)
    return current.reshape(score.shape)


@pytest.mark.parametrize("mode", ["uniform", "rgb"])
@pytest.mark.parametrize("shape", [(1, 1), (2, 5), (5, 4)])
def test_sparse_operator_matches_dense_f64_and_preserves_range(mode, shape):
    rng = np.random.default_rng(7)
    score = rng.uniform(-2, 4, shape).astype(np.float32)
    guide = rng.random((*shape, 3), dtype=np.float32)
    actual = refine(score, mode, guide=guide)
    expected = dense_oracle(score, guide, mode, 2, .5, 3, .1)
    assert actual.dtype == np.float32 and np.allclose(actual, expected, rtol=2e-6, atol=2e-6)
    assert actual.min() >= score.min()-1e-6 and actual.max() <= score.max()+1e-6
    constant = refine(np.full(shape, 3.25, np.float32), mode, guide=guide)
    assert np.max(np.abs(constant-3.25)) <= 2e-6


def test_operator_rejects_silent_precision_loss_or_wrong_geometry():
    with pytest.raises(ValueError, match="F32 score"):
        refine(np.ones((3, 4), dtype=np.float64), "uniform")
    with pytest.raises(ValueError, match="RGB guidance"):
        refine(np.ones((3, 4), dtype=np.float32), "rgb", guide=np.zeros((4, 3, 3), np.float32))
