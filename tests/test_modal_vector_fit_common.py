import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_vector_fit_common import above_counts, calibrate, derivative, records


def test_threshold_curves_use_strict_comparator_at_grid_boundaries():
    values = np.array([0., .1, .15, .2, 1.])
    thresholds = [.1, .2, .9]
    assert above_counts(values, thresholds).tolist() == [int(np.sum(values > t)) for t in thresholds]


def test_calibration_requires_normal_safety_and_noncollapsed_unseen_family():
    cfg = {'thresholds': [.2, .8], 'normal_image_fpr_max': .1, 'normal_pixel_fpr_max': .001,
           'minimum_worst_family_synthetic_f1': .1}
    normals = [{'id': 'a', 'family': 'normal', 'above': [10, 0], 'pixels': 100}]
    synthetic = [{'family': f, 'tp': [10, 10], 'fp': [0, 0], 'positives': 10} for f in ('stable', 'ring')]
    assert calibrate(normals, synthetic, cfg)['threshold'] == .8
    synthetic[-1]['tp'] = [0, 0]
    assert not calibrate(normals, synthetic, cfg)['passed']


def test_ring_is_deterministic_and_never_appears_in_optimizer_records():
    image = np.full((1024, 1024, 3), 100, np.uint8)
    a, mask = derivative(image, 'can', 'can/train/good/001_regular.png', 'ring')
    b, other = derivative(image, 'can', 'can/train/good/001_regular.png', 'ring')
    assert np.array_equal(a, b) and np.array_equal(mask, other) and mask.any()
    assert np.array_equal(np.any(a != image, axis=2), mask)
    rows = records({'bank': ['can/train/good/000_regular.png'], 'head_train': ['can/train/good/001_regular.png'],
                    'head_holdout': ['can/train/good/002_regular.png']})
    assert all(r['kind'] != 'ring' for r in rows if r['role'] == 'head_train')
