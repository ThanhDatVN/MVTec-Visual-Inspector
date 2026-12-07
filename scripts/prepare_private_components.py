"""Allocate full private compute from the fixed lane's completed public timings."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from modal_round14_common import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("mining", "pca"), required=True)
    args = parser.parse_args()
    lane = args.lane
    folder = Path("reports/studies/modal/round30-" + lane + "-shadow")
    result = json.loads((folder / "result.json").read_text())
    launch = json.loads((folder / "launch.json").read_text())
    assert result["passed"] and result["images"] == 1084
    cats = list(result["categories"])
    inputs = json.loads(Path("artifacts/private-export/input-manifest.json").read_text())["records"]
    images = {c: sum(r["category"] == c for r in inputs) for c in cats}
    seconds, measurements = {}, {}
    for c in cats:
        doc = json.loads((folder / c / "query.json").read_text())
        assert doc["passed"] and max(doc["maximum_relative_rms"].values()) == 0
        warm = float(np.mean(doc["query_seconds"][1:])) if lane == "pca" else float(np.quantile(doc["query_seconds"][1:], .99))
        # Full public measurements include RGB checksums and durable map IO.
        bound = (1.20 if lane == "pca" else 1.25) * (doc["load_seconds"] + doc["query_seconds"][0] + warm * images[c]) + 120
        seconds[c] = 30 * math.ceil(bound / 30)
        measurements[c] = {"public_query_metadata_sha256": sha(folder / c / "query.json"), "warm_mean_seconds" if lane == "pca" else "warm_p99_seconds": warm,
                           "load_seconds": doc["load_seconds"], "cold_query_seconds": doc["query_seconds"][0]}
    controller = sum(seconds.values()) + 600
    rates = launch["rates"]
    planned = (sum(s + 30 for s in seconds.values()) * rates["gpu"] + (controller + 30) * rates["controller"]) / 3600
    cfg = {"stage": "Frozen seed0 private component cache; fusion/export awaits joint public gate", "lane": lane,
           "account": 5 if lane == "mining" else 2, "categories": cats, "images": images,
           "seconds": seconds, "controller_seconds": controller, "measurements": measurements,
           "timing_policy": "ceil30(1.20*(load+cold_query+public_warm_mean*private_images)+120)" if lane == "pca" else "ceil30(1.25*(load+cold_query+public_warm_p99*private_images)+120)",
           "public_result_sha256": sha(folder / "result.json"), "budget_usd": math.ceil(planned * 100) / 100,
           "future_other_hold_usd": .3 if lane == "mining" else 1.0, "egress_hold_usd": .35 if lane == "mining" else .6,
           "allowed_overlap": [] if lane == "mining" else ["mvi-round36-original-classic"],
           "private_gt_opened": 0, "new_fit": False, "seed": 0, "fusion_export_blocked": True, "retries": 0}
    target = Path("configs/experiments/modal/round41-" + lane + "-private-v1.json")
    assert not (Path("reports/studies/modal/round41-" + lane + "-private") / "launch.json").exists()
    target.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(target), "planned_usd": planned, "budget_usd": cfg["budget_usd"], "seconds": seconds}))


if __name__ == "__main__":
    main()
