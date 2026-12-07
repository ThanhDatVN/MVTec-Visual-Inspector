"""Native storage may narrow only when every numeric value is preserved."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from research_native_float32 import exact_postprocess_map

from inspector.models.base import postprocess_map


@pytest.mark.parametrize("size", [(113, 79), (19, 11)])
def test_storage_is_exact_after_irregular_native_interpolation(size):
    raw = np.random.default_rng(8).random((11, 19), dtype=np.float32)
    expected = postprocess_map(raw, input_size=size, native_size=size, sigma=0.)
    stored = exact_postprocess_map(raw, input_size=size, native_size=size, sigma=0.)
    assert stored.dtype == np.float32 and np.array_equal(stored, expected)
    assert np.array_equal(stored.astype(np.float16), expected.astype(np.float16))


def test_storage_refuses_inexact_rounding_instead_of_changing_the_metric():
    raw = np.full((3, 5), .1, dtype=np.float64)
    with pytest.raises(ValueError, match="cannot be stored exactly"):
        exact_postprocess_map(raw, input_size=(5, 3), native_size=(5, 3), sigma=0.)
