import numpy as np
import pytest
from modal_full_protocol import measured_timeout, relative_rms


def test_relative_rms_reports_drift_without_hidden_backend_threshold():
    a = np.full((2, 3), 1.002)
    assert relative_rms(a, np.ones((2, 3))) == pytest.approx(.002)
    assert relative_rms(a, a) == 0
    with pytest.raises(ValueError):
        relative_rms(a, np.ones((3, 2)))
    with pytest.raises(ValueError):
        relative_rms(a, np.full((2, 3), np.inf))


def test_measured_timeout_includes_load_worst_query_margin_and_rounding():
    profile = {"passed": True, "load_seconds": 20, "query_seconds": [2, 3, 1]}
    assert measured_timeout(profile, 100) == 540
    assert measured_timeout(profile, 200) > measured_timeout(profile, 100)
    with pytest.raises(ValueError):
        measured_timeout({**profile, "passed": False}, 100)
    with pytest.raises(ValueError):
        measured_timeout(profile, 0)
