import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_round66_models import fixed_eigenspace, local_rank


def test_mixture_storage_never_exceeds_global_including_each_mean():
    for rank in (781, 518, 1057, 789):
        local = local_rank(rank)
        assert 0 <= (rank + 1) - 4 * (local + 1) <= 3


def test_fixed_rank_fit_recovers_known_subspace_and_orthogonal_residual():
    covariance = np.diag([1., 3., 5., 11.])
    mean = np.array([1., -2., 3., 4.])
    mu, basis, check = fixed_eigenspace((100, mean, covariance * 99), 2, np)
    query = mean + np.array([2., 3., 4., 5.])
    residual = query - mu - ((query-mu) @ basis) @ basis.T
    assert residual @ residual == 13
    assert max(check["orthogonality_error"], check["probe_error"]) < 1e-12
