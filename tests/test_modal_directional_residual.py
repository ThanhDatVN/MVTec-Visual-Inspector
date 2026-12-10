import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_directional_residual import numpy_corrected_energy, photometric


def test_removed_directions_leave_orthogonal_defect_energy_and_never_increase_norm():
    u = np.eye(4)[:, :2]
    r = np.array([[3.0, 4.0, 0.0, 0.0], [3.0, 4.0, 2.0, 1.0], [0.0, 0.0, 2.0, 1.0]])
    result = numpy_corrected_energy(r, u)
    assert np.array_equal(result, [0.0, 5.0, 5.0])
    assert np.all(result <= (r * r).sum(1))


def test_correction_is_invariant_to_added_response_components():
    rng = np.random.default_rng(3)
    u = np.linalg.qr(rng.normal(size=(7, 3)))[0]
    r = rng.normal(size=(13, 7))
    shifted = r + rng.normal(size=(13, 3)) @ u.T
    assert np.allclose(numpy_corrected_energy(r, u), numpy_corrected_energy(shifted, u))
    with pytest.raises(ValueError):
        numpy_corrected_energy(r, u * 2)


def test_fixed_photometry_preserves_geometry_and_only_local_crop_for_local_view():
    image = np.full((100, 200, 3), 100, dtype=np.uint8)
    for name in ("gain080", "gain120", "gradient", "shadow", "local"):
        changed = photometric(image, name)
        assert changed.dtype == image.dtype and changed.shape == image.shape
    local = photometric(image, "local")
    assert np.all(local[40:60, 80:120] == 75)
    assert np.array_equal(local[:40], image[:40])
    assert np.array_equal(photometric(image, "gain120"), image + 20)
