import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_fixed_reference_nn import numpy_scores


def test_both_layers_keep_fused_reference_even_when_deep_layer_prefers_another():
    q = np.array([[[1.0, 0.0]], [[0.2, np.sqrt(0.96)]]])
    b = np.array([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]])
    result = numpy_scores(q, b, np.eye(2)[:, :1])
    assert result["indices"].tolist() == [0]
    assert np.isclose(result["directional"][0], np.sqrt(0.96) / 2)
    assert np.linalg.norm(q[1, 0] - b[1, 1]) < np.linalg.norm(q[1, 0] - b[1, 0])


def test_identity_scalar_and_empty_projector_preserve_raw_score():
    rng = np.random.default_rng(9)
    q, b = rng.normal(size=(2, 7, 5)), rng.normal(size=(2, 13, 5))
    result = numpy_scores(q, b, np.empty((5, 0)))
    assert np.array_equal(result["raw"], result["scalar"])
    assert np.allclose(result["raw"], result["directional"])


def test_complete_deep_projection_keeps_shallow_residual_and_never_changes_index():
    rng = np.random.default_rng(17)
    q, b = rng.normal(size=(2, 7, 5)), rng.normal(size=(2, 13, 5))
    plain = numpy_scores(q, b, np.empty((5, 0)))
    projected = numpy_scores(q, b, np.eye(5), alpha_squared=0)
    assert np.array_equal(plain["indices"], projected["indices"])
    assert np.allclose(projected["directional"], projected["scalar"])
    assert np.all(projected["directional"] <= plain["raw"])
