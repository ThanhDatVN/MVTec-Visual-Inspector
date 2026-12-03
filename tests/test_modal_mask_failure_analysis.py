import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_mask_failure_analysis import grid_counts, grid_oracle_f1


def test_grid_oracle_matches_exhaustive_masks_on_unequal_native_cell_areas():
    positive = np.array([1, 3, 2, 0])
    area = np.array([4, 6, 5, 4])
    expected = max(2 * np.dot(bits, positive) / max(1, np.dot(bits, area) + positive.sum())
                   for bits in itertools.product((0, 1), repeat=4))
    assert grid_oracle_f1(positive, area, positive.sum()) == expected


def test_nondivisible_work_grid_preserves_positive_pixels_and_has_sane_ceiling():
    truth = np.zeros((9, 11), dtype=bool)
    truth[1:3, 2:8] = True
    truth[8, 10] = True
    positive, area = grid_counts(truth)
    assert positive.sum() == truth.sum()
    assert np.all(positive <= area)
    assert 0 < grid_oracle_f1(positive, area, truth.sum()) <= 1
    full = np.ones((9, 11), dtype=bool)
    positive, area = grid_counts(full)
    assert grid_oracle_f1(positive, area, full.sum()) == 1
