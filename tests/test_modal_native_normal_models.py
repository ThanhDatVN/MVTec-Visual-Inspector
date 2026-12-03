import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_native_normal_models import cluster_normal, fit_oas, fit_pca, residual_scores


def test_local_subspaces_detect_cross_mode_deviation_accepted_by_global_pca():
    t = np.linspace(-4, 4, 200)
    first = np.column_stack((t, np.zeros((len(t), 2))))
    second = first[:, [1, 0, 2]]
    mu, basis, _, _ = fit_pca(np.concatenate((first, second)))
    query = np.array([[2., 2., 0.]])
    assert residual_scores(query, mu, basis)[0] < 1e-12
    local = [fit_pca(x) for x in (first, second)]
    assert min(residual_scores(query, p[0], p[1])[0] for p in local) == pytest.approx(4.)


def test_pca_residual_is_translation_invariant_and_matches_known_axis():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(1000, 4)) * [20, 2, .03, .01]
    a, b, _, checks = fit_pca(x)
    offset = np.array([10, -7, 30, 200])
    c, d, _, _ = fit_pca(x + offset)
    np.testing.assert_allclose(residual_scores(x[:20], a, b), residual_scores(x[:20] + offset, c, d), atol=1e-10)
    assert checks['probe_expected_025'] == pytest.approx(.25)


def test_oas_scores_agree_with_independent_covariance_solve_on_singular_data():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(50, 8))
    x[:, 7] = x[:, 0]
    mu, whitener, cov, checks = fit_oas(x)
    query = rng.normal(size=(4, 8)) - mu
    expected = np.einsum('nd,dn->n', query, np.linalg.solve(cov, query.T))
    np.testing.assert_allclose(np.square(query @ whitener).sum(1), expected, rtol=1e-10)
    assert 0 < checks['shrinkage'] <= 1


def test_degenerate_normals_are_rejected():
    with pytest.raises(ValueError, match='degenerate'):
        fit_pca(np.ones((10, 3)))
    with pytest.raises(ValueError, match='positive definite'):
        fit_oas(np.ones((10, 3)))
    with pytest.raises(ValueError, match='distinct'):
        cluster_normal(np.ones((10, 3)), clusters=2)
