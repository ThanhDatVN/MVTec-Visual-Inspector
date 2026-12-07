"""Validate intervention locality, native padding support and paired ROI coordinates."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_round60_probe_core import box_for, perturb, roi_box, supports


def test_perturbation_never_changes_outside_original_box():
    image = np.full((137, 259, 3), 128, np.uint8)
    box = box_for(image.shape, (.75, .75), 8)
    changed = perturb(image, box)
    difference = np.any(changed != image, axis=-1)
    expected = np.zeros(image.shape[:2], bool)
    x0, y0, x1, y1 = box
    expected[y0:y1, x0:x1] = True
    np.testing.assert_array_equal(difference, expected)
    assert set(np.unique(changed[difference])) == {112, 144}
    assert np.sum(changed.astype(np.int16) - image) == 0


def test_partial_token_and_halo_partition_cover_padded_grid():
    support = supports((17, 9), (255, 127, 259, 131))
    assert support["local"].sum() == 4
    assert not np.any(support["local"] & support["halo"])
    np.testing.assert_array_equal(sum(m.astype(int) for m in support.values()), np.ones(153, int))


def test_crop_contains_all_interventions_and_stays_patch_aligned():
    for shape in ((1024, 2232, 3), (2048, 2448, 3), (1056, 4224, 3)):
        crop = roi_box(shape, (.25, .25))
        assert all(c % 16 == 0 for c in crop)
        for size in (2, 4, 8, 16, 32):
            x0, y0, x1, y1 = box_for(shape, (.25, .25), size)
            assert crop[0] <= x0 < x1 <= crop[2] and crop[1] <= y0 < y1 <= crop[3]
            image = np.full(shape, 128, np.uint8)
            a = perturb(image, (x0, y0, x1, y1))[crop[1]:crop[3], crop[0]:crop[2]]
            b = perturb(image[crop[1]:crop[3], crop[0]:crop[2]], (x0-crop[0], y0-crop[1], x1-crop[0], y1-crop[1]))
            np.testing.assert_array_equal(a, b)
