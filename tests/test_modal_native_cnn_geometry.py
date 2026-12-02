import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_native_cnn_training import lattice_indices


def test_lattice_keeps_normal_candidate_budget_and_spatial_correspondence():
    a = lattice_indices((40, 160))
    b = lattice_indices((120, 480))
    assert len(a) == len(b) == 1024
    assert len(set(a.tolist())) == len(set(b.tolist())) == 1024
    ay, ax = np.divmod(a, 160)
    by, bx = np.divmod(b, 480)
    assert np.max(np.abs((ay + .5) / 40 - (by + .5) / 120)) <= 1 / 40
    assert np.max(np.abs((ax + .5) / 160 - (bx + .5) / 480)) <= 1 / 160
    assert np.array_equal(a, lattice_indices((40, 160)))


def test_lattice_refuses_a_silent_smaller_candidate_budget():
    with pytest.raises(ValueError):
        lattice_indices((8, 30))
