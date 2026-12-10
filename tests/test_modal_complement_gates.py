"""Global improvement must retain the worst-category floor and locked primary."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from modal_round18_complement import ARMS, verdict  # noqa: E402


def inputs():
    cfg = json.loads((ROOT / "configs/experiments/modal/round18-complement-screen-v1.json").read_text())
    rows = {c: {"aupro_005": {n: dict.fromkeys(("all", "regular", "shift"), .5 if n in ("current", "mining_tail", "pca_tail") else .53)
                              for n in ARMS}} for c in cfg["categories"]}
    return rows, cfg


def test_full_coverage_global_gain_can_pass():
    rows, cfg = inputs()
    assert verdict(rows, cfg)["passed"]


def test_one_category_regression_blocks_positive_macro():
    rows, cfg = inputs()
    for name in ("complement", "complement_f16"):
        rows["walnuts"]["aupro_005"][name] = dict.fromkeys(("all", "regular", "shift"), .474)
    result = verdict(rows, cfg)
    assert result["gates"]["current"]["checks"]["macro_aupro"]
    assert not result["passed"] and not result["gates"]["current"]["checks"]["worst_category"]


def test_diagnostic_winner_and_float32_gain_cannot_replace_locked_primary():
    rows, cfg = inputs()
    for row in rows.values():
        for name in ("joint_tail", "tail_union"):
            row["aupro_005"][name] = dict.fromkeys(("all", "regular", "shift"), .99)
        row["aupro_005"]["complement_f16"] = dict.fromkeys(("all", "regular", "shift"), .5)
    result = verdict(copy.deepcopy(rows), cfg)
    assert not result["passed"]
    assert result["quantization_max_absolute_metric_error"] > cfg["quantization_max_absolute_metric_error"]
