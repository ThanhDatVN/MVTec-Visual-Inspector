import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('component_mass', Path(__file__).parents[1] / 'scripts/modal_component_mass.py')
mass = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mass)


def test_background_peaks_do_not_keep_an_unrelated_component():
    score = np.ones((9, 12))
    mask = np.zeros_like(score, dtype=bool)
    score[0, 0] = 10000
    mask[2, 2:4] = True
    score[2, 2:4] = [2., 1.5]
    mask[6, 8] = True
    score[6, 8] = 1.1
    filtered, _ = mass.filter_components(score, mask, 1., .2)
    assert filtered[2, 2:4].all()
    assert not filtered[6, 8]
    assert not filtered[0, 0]
    assert filtered.sum() == 2


def test_below_threshold_image_mark_has_zero_component_evidence():
    score = np.full((5, 5), .5)
    mask = np.zeros((5, 5), bool)
    score[2, 2], mask[2, 2] = .95, True
    filtered, evidence = mass.filter_components(score, mask, 1., 0.)
    assert not filtered.any()
    assert evidence.tolist() == [0.]


def test_strict_cutoff_drops_the_calibration_maximum_without_new_pixels():
    score = np.array([[3., 1., 1., 2.], [1., 1., 1., 1.]])
    mask = np.array([[True, False, False, True], [False, False, False, False]])
    filtered, _ = mass.filter_components(score, mask, 1., 1.)
    assert filtered.tolist() == [[True, False, False, False], [False, False, False, False]]
    with pytest.raises(ValueError):
        mass.filter_components(score, mask, 0., 1.)
