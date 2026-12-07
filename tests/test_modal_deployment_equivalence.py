import numpy as np
from modal_deployment_equivalence import compare_base


def test_equivalence_preserves_historical_failure_and_detects_gate_crossing():
    expected = np.full((3, 4), .8, np.float32)
    actual = expected.copy()
    actual[0, 0] += .000002
    check = compare_base(actual, expected, (16, 12))
    assert not check["historical_1e7_gate_passed"]
    assert check["delivery_equivalence_passed"]
    actual[:] = 1.000001
    expected[:] = .999999
    check = compare_base(actual, expected, (16, 12))
    assert check["relative_rms"] < 1e-5 and check["native_float16_maximum_ulp"] == 0
    assert check["fusion_gate_changed_pixels"] == 12
    assert not check["delivery_equivalence_passed"]
