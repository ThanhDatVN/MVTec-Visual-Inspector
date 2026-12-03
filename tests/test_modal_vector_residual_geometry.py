import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_vector_residual_model import crop_window, roles, windows


def test_native_windows_cover_once_with_fixed_padded_context():
    for h, w in ((41, 67), (1056, 4224), (2048, 2448), (1024, 1025)):
        covered = np.zeros((h, w), dtype=np.uint8)
        image = np.zeros((h, w, 3), dtype=np.uint8)
        for y, x in windows(h, w):
            covered[y[2]:y[3], x[2]:x[3]] += 1
            assert crop_window(image, (y, x)).shape == (1024, 1024, 3)
        assert np.all(covered == 1)


def test_source_roles_are_disjoint_and_independent_of_input_order():
    ids = [f'can/train/good/{i:03d}_regular.png' for i in range(120)]
    a = roles(ids, 'can')
    assert a == roles(list(reversed(ids)), 'can')
    assert {name: len(values) for name, values in a.items()} == {'bank': 48, 'head_train': 32, 'head_holdout': 16}
    assert len(set().union(*map(set, a.values()))) == 96
