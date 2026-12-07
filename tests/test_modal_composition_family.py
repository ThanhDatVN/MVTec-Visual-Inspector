"""Select one global recipe; local category wins cannot override safeguards."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from modal_composition_family import select  # noqa: E402


def inputs():
    cfg = json.loads((ROOT / "configs/experiments/modal/round21-composition-family-v1.json").read_text())
    scores = {"current": .5, "mining_tail": .52, "pca_tail": .5, "max3": .53, "add3": .55, "max10": .56, "add10": .60}
    rows = {}
    for cat in cfg["categories"]:
        metrics = {n: dict.fromkeys(("all", "regular", "shift"), value) for n, value in scores.items()}
        metrics.update({n + "_f16": dict(metrics[n]) for n in cfg["variants"]})
        rows[cat] = {"aupro_005": metrics}
    return rows, cfg


def test_global_winner_must_pass_every_category_floor():
    rows, cfg = inputs()
    for name in ("add10", "add10_f16"):
        rows["walnuts"]["aupro_005"][name] = dict.fromkeys(("all", "regular", "shift"), .47)
    result = select(rows, cfg, validated_max3=True)
    assert result["winner"] == "max10" and not result["choices"]["add10"]["passed"]
    assert result["selected_recipe"] == {"operation": "max", "tail_clip": 10}
    assert not result["category_or_seed_switching"]


def test_no_candidate_gain_can_only_keep_an_already_validated_control():
    rows, cfg = inputs()
    for row in rows.values():
        for name in cfg["variants"]:
            for field in (name, name + "_f16"):
                row["aupro_005"][field] = dict.fromkeys(("all", "regular", "shift"), .5)
    kept = select(rows, cfg, validated_max3=True)
    assert kept["passed"] and kept["winner"] == "max3" and kept["retained_validated_control"]
    assert not kept["new_candidates_passed"]
    assert not select(rows, cfg, validated_max3=False)["passed"]
