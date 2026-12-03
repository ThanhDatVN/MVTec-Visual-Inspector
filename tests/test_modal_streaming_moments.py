import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_streaming_moments import merge_moments


def test_streaming_covariance_matches_two_pass_with_unequal_shifted_blocks():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(111, 8)) + np.arange(8) * 1e5
    state = None
    for block in (x[:9], x[9:32], x[32:]):
        state = merge_moments(state, block)
    count, mean, moment = state
    assert count == len(x)
    np.testing.assert_allclose(mean, x.mean(0), atol=1e-9)
    np.testing.assert_allclose(moment / (count - 1), np.cov(x, rowvar=False), atol=1e-9)
