from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("residual_stats", Path(__file__).resolve().parents[1] / "scripts/modal_residual_statistics.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def moments(f, p):
    return {"f": f.sum(axis=1), "p": p.sum(axis=1), "ff": (f * f).sum(axis=1),
            "pp": (p * p).sum(axis=1), "fp": (f * p).sum(axis=1)}


def test_streamed_moments_match_direct_normal_least_squares_and_residual_population():
    rng = np.random.default_rng(141)
    p = rng.normal(size=(2, 57, 9))
    f = np.array([2., .4])[:, None, None] * p + rng.normal(size=(2, 57, 9)) * np.arange(1, 10) / 10
    chunks = [moments(f[:, a:b], p[:, a:b]) for a, b in ((0, 11), (11, 49), (49, 57))]
    fitted = MODULE.fit_statistics({n: sum(c[n] for c in chunks) for n in chunks[0]}, 57, .1)
    # An independent direct least-squares solve per group, without sufficient moments.
    alpha = np.array([np.linalg.lstsq(b.reshape(-1, 1), a.ravel(), rcond=None)[0][0] for a, b in zip(f, p)])
    r = f - alpha[:, None, None] * p
    variance = r.var(axis=1)
    scale = .9 * variance + .1 * variance.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(fitted["alpha"], alpha, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fitted["mu"], r.mean(axis=1), atol=1e-12)
    np.testing.assert_allclose(fitted["denominator"], scale, atol=1e-12)
    scores = MODULE.numpy_scores(f, p, fitted)
    np.testing.assert_allclose(scores["aligned_l2"], np.mean(r * r, axis=(0, 2)), atol=1e-12)
    np.testing.assert_allclose(scores["residual_z"], np.mean((r - r.mean(axis=1)[:, None]) ** 2 / scale[:, None], axis=(0, 2)), atol=1e-12)
    assert abs(scores["aligned_l2"].mean() - fitted["fit_l2_mean"]) < 1e-12
    assert abs(scores["residual_z"].mean() - fitted["fit_z_mean"]) < 1e-12


def test_positive_prediction_scale_is_removed_by_fit_normal_alignment():
    rng = np.random.default_rng(44)
    p = rng.normal(size=(2, 41, 7))
    f = 2 * p + rng.normal(size=p.shape)
    base = MODULE.fit_statistics(moments(f, p), 41, .1)
    scaled = MODULE.fit_statistics(moments(f, 13 * p), 41, .1)
    a, b = MODULE.numpy_scores(f, p, base), MODULE.numpy_scores(f, 13 * p, scaled)
    for n in a:
        np.testing.assert_allclose(a[n], b[n], atol=1e-12)


def test_collapsed_prediction_is_rejected():
    with pytest.raises(ValueError, match="collapsed"):
        MODULE.fit_statistics(moments(np.ones((2, 3, 4)), np.zeros((2, 3, 4))), 3, .1)
