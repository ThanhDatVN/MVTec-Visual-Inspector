import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_local_subspaces import joint_minimum, replay_error


def test_joint_component_cannot_mix_different_modes_across_layers():
    # Each layer likes a different component. Independent minima would falsely yield zero.
    residuals = np.array([[[[0.0]], [[10.0]]], [[[10.0]], [[0.0]]]])
    assert joint_minimum(residuals, [1.0, 1.0]).item() == 5.0


def test_k1_and_duplicate_components_reduce_to_global_weighted_residual():
    rng = np.random.default_rng(4)
    residuals = rng.random((2, 1, 3, 7))
    expected = (residuals[0, 0] / 2 + residuals[1, 0] / 3) / 2
    assert np.allclose(joint_minimum(residuals, [2, 3]), expected)
    assert np.array_equal(
        joint_minimum(np.repeat(residuals, 4, axis=1), [2, 3]), joint_minimum(residuals, [2, 3])
    )


def test_replay_gate_rejects_drift_and_invalid_normalization():
    assert replay_error(np.ones((2, 4)), np.ones((2, 4))) == 0
    with pytest.raises(ValueError):
        replay_error(np.ones((2, 4)) * 1.001, np.ones((2, 4)))
    with pytest.raises(ValueError):
        joint_minimum(np.ones((2, 4, 3, 7)), [0, 1])
    with pytest.raises(ValueError):
        joint_minimum(np.ones((2, 4, 3, 7)) * np.nan, [1, 1])
