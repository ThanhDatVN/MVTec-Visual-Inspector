from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "diagnostic", Path(__file__).resolve().parents[1] / "scripts/modal_layer_diagnostics.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_native_fp_bands_and_operating_point_counts():
    truth = np.zeros((2, 100), bool)
    truth[0, 0] = True
    score = np.zeros(truth.shape, np.float32)
    score[0, [0, 4, 16, 64, 65]] = 1.0
    distance = cv2.distanceTransform((~truth).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    counts = MODULE.empty_counts()
    MODULE.add_diagnostic(counts, score, truth, distance)
    result = MODULE.finish_diagnostic(counts)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 4, 0)
    assert result["fp_distance_bands_le4_le16_le64_over64"] == [1, 1, 1, 1]
    assert result["anomalous_fp_fraction_over64px"] == 0.25
    assert result["background_false_positive_rate"] == 4 / 199


def test_normal_and_missed_positive_counts_and_shape_guard():
    counts = MODULE.empty_counts()
    MODULE.add_diagnostic(counts, np.array([[0.5, 2.0]], np.float32), np.zeros((1, 2), bool))
    assert counts["fp"] == 1 and counts["gt_pixels"] == 0
    MODULE.add_diagnostic(counts, np.zeros((1, 2), np.float32), np.ones((1, 2), bool))
    assert counts["fn"] == 2 and counts["images"] == 2
    with pytest.raises(ValueError):
        MODULE.add_diagnostic(counts, np.zeros((2, 1)), np.zeros((1, 2)))
