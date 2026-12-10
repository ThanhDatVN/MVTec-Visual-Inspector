import numpy as np
import pytest
from server_selected_recipe import selected


def test_fixed_recipe_clips_both_suppliers_and_preserves_base_gate():
    base = np.array([[.9, 1., 2.]], np.float32)
    pca = np.array([[9., 9., 0.]], np.float32)
    hm = np.array([[99., 99., 2.]], np.float32)
    tail = {"q95": 1., "q99": 2., "width": 1.}
    np.testing.assert_allclose(selected(base, pca, hm, tail), [[.9, 2.3, 2.1]])
    with pytest.raises(ValueError):
        selected(base, pca[:, :2], hm, tail)
    with pytest.raises(ValueError):
        selected(base.astype(np.float64), pca, hm, tail)
