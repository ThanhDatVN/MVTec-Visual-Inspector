import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_mask_statistics import object_groups, paired_object_bootstrap


def fixture():
    ids, labels, counts = [], [], []
    for label, kind in ((0, 'good'), (1, 'bad')):
        for obj in range(3):
            for condition in ('regular', 'shift_1'):
                ids.append(f'cat/test_public/{kind}/{obj:03d}_{condition}.png')
                labels.append(label)
                c = [10, 2, 3, 1, 0, 0, 0] if label else [0, 3, 0, 0, 1, 0, 0]
                counts.append([c, c])
    return {'ids': ids, 'labels': labels, 'counts': counts}


def test_identical_masks_have_zero_paired_uncertainty_and_captures_share_groups():
    row = fixture()
    groups = object_groups(row['ids'], row['labels'])
    assert groups[0] == groups[1] and groups[0] != groups[2]
    result = paired_object_bootstrap({'cat': row}, resamples=100)
    assert result['macro_segf1_delta_ci95'] == [0., 0.]
    assert result['macro_classf1_delta_ci95'] == [0., 0.]
    assert result['categories']['cat']['objects_by_label'] == {'0': 3, '1': 3}


def test_paired_delta_reverses_when_policies_swap():
    row = fixture()
    counts = np.asarray(row['counts'])
    counts[:, 1, 1] = 0
    row['counts'] = counts.tolist()
    positive = paired_object_bootstrap({'cat': row}, resamples=200, seed=12)
    row['counts'] = counts[:, ::-1].tolist()
    negative = paired_object_bootstrap({'cat': row}, resamples=200, seed=12)
    assert positive['macro_segf1_delta_ci95'][0] > 0
    assert np.allclose(negative['macro_segf1_delta_ci95'], -np.array(positive['macro_segf1_delta_ci95'])[::-1])


def test_object_parser_rejects_bad_identity_or_label():
    with pytest.raises(ValueError):
        object_groups(['cat/test_public/good/001_regular.png'], [1])
