"""Allocate fixed full classic inference after complete actual-output public quality proof."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from modal_round14_common import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", type=int, choices=(3, 4), default=4)
    args = parser.parse_args()
    studies = Path("reports/studies/modal")
    quality_path = studies / "full-deployment-public-quality.json"
    assert json.loads(quality_path.read_text())["passed"]
    folder = studies / "round48-proxy-public"
    launch = json.loads((folder / "launch.json").read_text())
    cats = launch["payload"]["contract"]["categories"]
    inputs = json.loads(Path("artifacts/private-export/input-manifest.json").read_text())["records"]
    counts = {c: sum(r["category"] == c for r in inputs) for c in cats}
    seconds, measurements = {}, {}
    for c in cats:
        d = json.loads((folder / c / "query.json").read_text())
        assert d["passed"] and d["strong_mask_pixels_preserved"]
        warm = float(np.mean(d["query_seconds"][1:]))
        seconds[c] = 30 * math.ceil((1.20 * (d["load_seconds"] + d["query_seconds"][0] + warm * counts[c]) + 120) / 30)
        measurements[c] = {"public_query_metadata_sha256": sha(folder / c / "query.json"), "warm_mean_seconds": warm}
    controller = sum(seconds.values()) + 600
    rates = launch["rates"]
    planned = (sum(s + 30 for s in seconds.values()) * rates["gpu"] + (controller + 30) * rates["controller"]) / 3600
    cfg = {"stage": "Full fixed combined-proxy classic inference after actual public quality and target-owner qualification",
           "account": args.account, "phase": "private", "categories": cats, "images": counts, "seconds": seconds,
           "controller_seconds": controller, "budget_usd": math.ceil(planned * 100) / 100, "measurements": measurements,
           "max_inflight": 4 if args.account == 4 else 2, "queue_allowance_seconds": max(seconds.values()) if args.account == 4 else 0,
           "timing_policy": "ceil30(1.20*(load+cold_query+public_warm_mean*N)+120)",
           "public_quality_sha256": sha(quality_path), "seed": 0, "new_fit": False, "private_gt_opened": 0, "retries": 0}
    path = Path("configs/experiments/modal/round51-proxy-private-v" + ("2" if args.account == 4 else "1") + ".json")
    assert not path.exists()
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"budget_usd": cfg["budget_usd"], "seconds": seconds}))


if __name__ == "__main__":
    main()
