import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_fusion_contributions import contribution_counts


def test_source_replacement_distinguishes_lost_hits_and_added_false_positives():
    cnn = np.array([.5, .5, .5, 2.])
    control = np.array([2., .5, 2., 2.])
    candidate = np.array([.5, 2., 2., 2.])
    truth = np.array([True, False, False, True])
    row = contribution_counts(cnn, control, candidate, truth)
    assert row['control_only_tp'] == row['candidate_only_fp'] == 1
    assert row['dino_extra_tp'] == row['dino_extra_fp'] == 1
    assert row['pca_extra_tp'] == 0 and row['pca_extra_fp'] == 2
    assert row['cnn_tp'] == 1 and row['cnn_fp'] == 0


def test_source_must_preserve_cnn_and_share_geometry():
    a = np.ones(2)
    truth = np.zeros(2, bool)
    with pytest.raises(ValueError, match='monotone'):
        contribution_counts(a, a, a / 2, truth)
    with pytest.raises(ValueError, match='unaligned'):
        contribution_counts(a, a[:1], a, truth)
