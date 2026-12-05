"""Native normal calibration and independent supplier/mapping safeguards."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from modal_tail_calibration import ARMS, factorial_gates, fusion, normal_tail  # noqa: E402


def config():
    return json.loads((ROOT / "configs/experiments/modal/round15-tail-calibration-v1.json").read_text())


def rows():
    return {c: {"aupro_005": {n: dict.fromkeys(("all", "regular", "shift"), v)
                              for n, v in zip(ARMS, (.70, .67, .72, .75))}}
            for c in config()["categories"]}


def evaluate(data, **kwargs):
    return factorial_gates(data, config(), normal_passed=True, replay_passed=True, **kwargs)


def test_current_formula_replays_bit_exact_and_keeps_support():
    rng = np.random.default_rng(17)
    base = rng.uniform(.1, 2, (13, 19)).astype(np.float32)
    supplier = rng.uniform(.5, 8, base.shape).astype(np.float32)
    expected = base + .1 * np.clip(supplier - 1, 0, 3) * (base >= 1)
    assert np.array_equal(fusion(base, supplier), expected)
    tail = fusion(base, supplier, tail={"q95": 1., "q99": 1.5})
    assert np.array_equal(tail[base < 1], base[base < 1])
    assert np.all(tail >= base) and np.all(tail <= base + np.float32(.3))


def test_tail_landmarks_and_clipping():
    base = np.ones((1, 5), dtype=np.float32)
    supplier = np.array([[.5, 1, 1.5, 2, 4]], dtype=np.float32)
    np.testing.assert_allclose(fusion(base, supplier, tail={"q95": 1., "q99": 1.5}),
                               [[1, 1, 1.1, 1.2, 1.3]], rtol=0, atol=1e-7)


@pytest.mark.parametrize("tail", [{"q95": 1., "q99": 1.}, {"q95": 2., "q99": 1.},
                                  {"q95": 1., "q99": np.nan}, {"q95": 0., "q99": 1.}])
def test_degenerate_tail_stops_without_epsilon_fallback(tail):
    with pytest.raises(ValueError, match="tail"):
        fusion(np.ones((2, 2), np.float32), np.ones((2, 2), np.float32), tail=tail)


def test_native_histogram_agrees_with_existing_threshold_implementation():
    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import validation_thresholds

    rng = np.random.default_rng(91)
    arrays = [rng.uniform(.1, 2, (7, 11)).astype(np.float32) for _ in range(3)]
    records = [{"id": f"wallplugs/validation/good/{i:03d}_regular.png", "native": [37, 23], "label": 0, "mask": None}
               for i in range(3)]
    calls = []

    def load(row):
        calls.append(row["id"])
        return arrays[records.index(row)]

    result = normal_tail(records, load)
    native = [postprocess_map(a, input_size=(37, 23), native_size=(37, 23), sigma=0.) for a in arrays]
    expected = validation_thresholds(iter(native), min(float(a.min()) for a in arrays), max(float(a.max()) for a in arrays), rates=(.05, .01))
    assert result["q95"] == expected["q0.05"] and result["q99"] == expected["q0.01"]
    assert result["native_pixels"] == 3 * 37 * 23 and len(calls) == 6
    assert not result["image_fpr_claim"]


@pytest.mark.parametrize("change", [{"id": "wallplugs/test_public/good/000.png"}, {"label": 1}, {"mask": "gt.png"}])
def test_non_normal_validation_stops_before_loading_arrays(change):
    record = {"id": "wallplugs/validation/good/000.png", "native": [9, 9], "label": 0, "mask": None, **change}
    opened = []
    with pytest.raises(ValueError, match="validation/good"):
        normal_tail([record], lambda row: opened.append(row))
    assert not opened


def test_constant_normal_map_is_rejected():
    row = {"id": "wallplugs/validation/good/000.png", "native": [9, 9], "label": 0, "mask": None}
    with pytest.raises(ValueError, match="constant"):
        normal_tail([row], lambda row: np.ones((3, 3), np.float32))


def test_all_three_contrasts_pass_and_interaction_is_reported():
    result = evaluate(rows())
    assert result["passed"]
    assert result["factorial_interaction_macro"]["all"] == pytest.approx(.06)


def test_pca_tail_control_can_reject_a_gain_against_historical_f7():
    data = rows()
    for row in data.values():
        row["aupro_005"]["pca_tail"] = dict.fromkeys(("all", "regular", "shift"), .78)
    result = evaluate(data)
    assert result["gates"]["primary"]["passes_fusion_pilot"]
    assert not result["gates"]["supplier_at_tail"]["passes_fusion_pilot"]
    assert not result["passed"]


def test_macro_cannot_hide_category_or_shift_regression():
    data = rows()
    data["wallplugs"]["aupro_005"]["mining_tail"]["all"] = .68
    result = evaluate(data)
    assert result["gates"]["primary"]["checks"]["macro_aupro"]
    assert not result["gates"]["primary"]["checks"]["worst_category"]
    assert not result["passed"]
    shifted = rows()
    for row in shifted.values():
        row["aupro_005"]["mining_tail"]["shift"] = .69
    assert not evaluate(shifted)["passed"]


@pytest.mark.parametrize("normal,replay", [(False, True), (True, False), (False, False)])
def test_quality_never_overrides_missing_operational_barrier(normal, replay):
    result = factorial_gates(rows(), config(), normal_passed=normal, replay_passed=replay)
    assert not result["passed"]


def test_missing_arm_or_nonfinite_metric_fails_closed():
    data = rows()
    missing = deepcopy(data)
    del missing["wallplugs"]["aupro_005"]["pca_tail"]
    with pytest.raises(ValueError, match="four"):
        evaluate(missing)
    data["wallplugs"]["aupro_005"]["mining_tail"]["all"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate(data)
