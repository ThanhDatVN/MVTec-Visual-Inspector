"""Full-coverage gates must not promote a gain carried only by the old pilot."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_eight_category_gates import evaluate


def config():
    cats = ["can", "fabric", "fruit_jelly", "rice", "vial", "walnuts"]
    rules = {"macro_aupro_delta_min": .015, "worst_category_aupro_delta_min": -.02, "regular_shift_macro_delta_min": 0}
    return {"categories": cats, "all_categories": [*cats, "sheet_metal", "wallplugs"],
            "decisions": {"primary": rules, "extension_objective": {**rules, "macro_aupro_delta_min": .01},
                          "supplier_at_tail": {**rules, "macro_aupro_delta_min": 0}}, "quantization_max_absolute_metric_error": .003}


def rows():
    return {c: {"mask_reference_equal": True, "aupro_005": {n: dict.fromkeys(("all", "regular", "shift"), v)
            for n, v in {"current": .68, "pca_tail": .70, "std": .65, "hm": .68, "std_tail": .69, "hm_tail": .72, "hm_tail_f16": .7199}.items()}}
            for c in config()["all_categories"]}


def test_all_locked_contrasts_and_precision_pass():
    assert evaluate(rows(), config(), operational_passed=True)["passed"]


def test_known_category_gains_cannot_hide_six_category_objective_failure():
    data = rows()
    for c in config()["categories"]:
        data[c]["aupro_005"]["hm"] = dict.fromkeys(("all", "regular", "shift"), .64)
    result = evaluate(data, config(), operational_passed=True)
    assert result["gates"]["primary"]["passes_fusion_pilot"]
    assert not result["gates"]["extension_objective"]["passes_fusion_pilot"] and not result["passed"]


def test_mask_or_quantization_regression_blocks_an_ap_gain():
    data = rows()
    data["can"]["mask_reference_equal"] = False
    assert not evaluate(data, config(), operational_passed=True)["passed"]
    data = rows()
    data["can"]["aupro_005"]["hm_tail_f16"]["shift"] -= .004
    result = evaluate(data, config(), operational_passed=True)
    assert not result["quantization_passed"] and not result["passed"]


def test_missing_category_or_metric_fails_closed():
    data = rows()
    del data["can"]
    with pytest.raises(ValueError, match="eight"):
        evaluate(data, config(), operational_passed=True)
    data = rows()
    data["can"]["aupro_005"]["hm"]["all"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        evaluate(data, config(), operational_passed=True)


def test_quality_does_not_override_operational_failure():
    assert not evaluate(rows(), config(), operational_passed=False)["passed"]
