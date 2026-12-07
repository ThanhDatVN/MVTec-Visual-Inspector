"""Support changes are bounded; saturation and absent supplier evidence agree."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from research_support_gates import compose


def test_gate_only_changes_weak_base_support():
    b = np.array([[0, .5, 1, 2]], np.float32)
    p = np.full_like(b, 5)
    h = np.full_like(b, 20)
    tail = {"q95": 1, "q99": 2, "width": 1}
    hard, soft, ungated = [compose(b, p, h, tail, m) for m in ("hard", "soft", "ungated")]
    np.testing.assert_allclose(hard, [[0, .5, 2.3, 3.3]])
    np.testing.assert_allclose(soft, [[0, 1.15, 2.3, 3.3]])
    np.testing.assert_allclose(ungated, [[1.3, 1.8, 2.3, 3.3]])
    assert np.all(hard <= soft) and np.all(soft <= ungated)
    for m in ("hard", "soft", "ungated"):
        np.testing.assert_array_equal(compose(b, np.ones_like(b), np.ones_like(b), tail, m), b)


def test_gate_rejects_invalid_components_and_unregistered_policy():
    b = np.ones((2, 3), np.float32)
    tail = {"q95": 1, "q99": 2, "width": 1}
    with pytest.raises(ValueError):
        compose(b, b[:, :1], b, tail, "soft")
    with pytest.raises(ValueError):
        compose(b, b, b, tail, "category_specific")
    with pytest.raises(ValueError):
        compose(b, b, b, {**tail, "width": 0}, "ungated")
