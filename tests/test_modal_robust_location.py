from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("location", Path(__file__).resolve().parents[1] / "scripts/modal_robust_location.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_image_common_channel_offset_cancels_on_a_rectangular_grid():
    rng = np.random.default_rng(22)
    r = rng.normal(size=(1, 13 * 19, 7))
    offset = np.arange(7)[None, None] * .37
    centered = r - MODULE.numpy_location(r, (19, 13))[:, None]
    shifted = r + offset - MODULE.numpy_location(r + offset, (19, 13))[:, None]
    np.testing.assert_allclose(centered, shifted, atol=1e-12)


def test_local_feature_error_survives_but_uniform_global_fault_is_erased():
    r = np.zeros((1, 16, 24, 3))
    r[:, 2:4, 3:6] = [1., 2., 3.]
    flat = r.reshape(1, -1, 3)
    assert np.array_equal(MODULE.numpy_location(flat, (24, 16)), np.zeros((1, 3)))
    # Explicitly document the method's inability to distinguish a uniform fault from nuisance.
    uniform = np.full_like(flat, 3.)
    assert np.array_equal(uniform - MODULE.numpy_location(uniform, (24, 16))[:, None], np.zeros_like(uniform))


def test_bad_spatial_geometry_is_rejected():
    with pytest.raises(ValueError, match="token count"):
        MODULE.numpy_location(np.zeros((1, 16, 3)), (5, 3))


def test_even_block_count_uses_lower_order_statistic_instead_of_average_median():
    r = np.repeat(np.arange(64, dtype=float)[None, :, None], 3, axis=2)
    np.testing.assert_array_equal(MODULE.numpy_location(r, (8, 8)), np.full((1, 3), 31.))
