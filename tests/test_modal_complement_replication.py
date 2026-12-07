"""Strong fused maps cannot conceal an unreplicated paired training objective."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from modal_round19_scoring import ARMS, verdict  # noqa: E402


def inputs():
    cfg = json.loads((ROOT / "configs/experiments/modal/round19-confirm-screen-v2.json").read_text())
    values = {"current": .5, "pca_tail": .5, "std": .5, "hm": .53, "mining_tail": .53, "max3": .53, "complement": .55, "complement_f16": .55}
    rows = {c: {"aupro_005": {n: dict.fromkeys(("all", "regular", "shift"), values[n]) for n in ARMS}, "mask_reference_equal": True}
            for c in cfg["categories"]}
    return rows, cfg


def test_fused_improvement_still_requires_paired_objective_replication():
    rows, cfg = inputs()
    assert verdict(rows, cfg)["passed"]
    for row in rows.values():
        row["aupro_005"]["hm"] = dict.fromkeys(("all", "regular", "shift"), .49)
    result = verdict(rows, cfg)
    assert result["gates"]["primary"]["passes_fusion_pilot"]
    assert not result["passed"] and not result["gates"]["objective"]["passes_fusion_pilot"]


def test_mask_replay_is_required_even_if_all_map_gains_pass():
    rows, cfg = inputs()
    rows["can"]["mask_reference_equal"] = False
    assert not verdict(rows, cfg)["passed"]
