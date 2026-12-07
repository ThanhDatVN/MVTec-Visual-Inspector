"""Independent full-token oracles for streamed covariance and directed mapping."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_round62_math import paired_moments, project_moments, reduced_rank


def test_streamed_cross_covariance_matches_two_pass_with_offsets():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(103, 5)) + 1e6
    y = x @ rng.normal(size=(5, 3)) + rng.normal(size=(103, 3)) * .01
    state = None
    for a, b in ((0, 7), (7, 60), (60, 103)):
        state = paired_moments(state, x[a:b], y[a:b])
    n, mx, my, xx, xy, yy = state
    assert n == 103
    np.testing.assert_allclose(mx, x.mean(0), rtol=0, atol=1e-9)
    np.testing.assert_allclose(my, y.mean(0), rtol=0, atol=1e-8)
    np.testing.assert_allclose(xy, (x-x.mean(0)).T @ (y-y.mean(0)), rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(xx, np.cov(x.T)*(n-1), rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(yy, np.cov(y.T)*(n-1), rtol=1e-8, atol=1e-7)
    q = np.linalg.qr(rng.normal(size=(5, 2)))[0]
    projected_mean, projected_cov = project_moments(mx, xx/(n-1), q)
    actual = x - (x @ q) @ q.T
    np.testing.assert_allclose(projected_mean, actual.mean(0), rtol=0, atol=1e-9)
    np.testing.assert_allclose(projected_cov, np.cov(actual.T), rtol=1e-8, atol=1e-8)


def test_full_rank_rrr_matches_direct_ridge_and_low_rank_recovers_relation():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 6))
    mapping = rng.normal(size=(6, 2)) @ rng.normal(size=(2, 5))
    y = x @ mapping
    n, _, _, xx, xy, _ = paired_moments(None, x, y)
    cxx, cxy = xx/(n-1), xy/(n-1)
    a, b, ridge = reduced_rank(cxx, cxy, 5, .001, np)
    oracle = np.linalg.solve(cxx + np.eye(6)*ridge, cxy)
    np.testing.assert_allclose(a @ b, oracle, rtol=1e-10, atol=1e-10)
    a, b, _ = reduced_rank(cxx, cxy, 2, 1e-12, np)
    np.testing.assert_allclose(a @ b, mapping, rtol=1e-9, atol=1e-9)
    a, b, ridge = reduced_rank(cxx, cxx, 2, .001, np)
    values, vectors = np.linalg.eigh(cxx)
    u = vectors[:, -2:]
    oracle_self = (u * (values[-2:] / (values[-2:] + ridge))[None]) @ u.T
    np.testing.assert_allclose(a @ b, oracle_self, rtol=1e-9, atol=1e-9)
