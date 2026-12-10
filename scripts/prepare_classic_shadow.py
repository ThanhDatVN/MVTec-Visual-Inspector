"""Preregister full-public classic component timeouts from normal-only timings."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path("reports/studies/modal")


def main():
    profiles, configs = {}, {}
    for lane in ("legacy", "native"):
        folder = ROOT / ("round36-" + lane + "-profile")
        launch = json.loads((folder / "launch.json").read_text())
        assert json.loads((folder / "result.json").read_text())["passed"]
        cats = launch["payload"]["contract"]["categories"]
        profiles[lane] = {c: json.loads((folder / c / "query.json").read_text()) for c in cats}
        images = {c: len(json.loads((Path("reports/studies/modal/round22-fitted-pack/staging/classic") / c / "index.json").read_text())["records"]["test_public"]) for c in cats}
        # First-image compilation is paid once, not once per public image.
        # Use the slower of the other two originals, plus the observed first
        # image and both model loads, with the same 1.5 margin and 60s reserve.
        seconds = {c: 30 * math.ceil((1.5 * (profiles[lane][c]["load_seconds"]
                    + profiles[lane][c]["query_seconds"][0]
                    + max(profiles[lane][c]["query_seconds"][1:3]) * images[c]) + 60) / 30) for c in cats}
        controller = sum(seconds.values()) + 600
        rates = launch["rates"]
        amount = (sum(s + 30 for s in seconds.values()) * rates["gpu"] + (controller + 30) * rates["controller"]) / 3600
        configs[lane] = {"stage": "All-public original classic component replay after normal delivery-equivalence gate",
                         "account": 2, "phase": "test_public", "lane": lane, "categories": cats, "images": images,
                         "seconds": seconds, "controller_seconds": controller, "budget_usd": math.ceil(amount * 100) / 100,
                         "allowed_overlap": ["mvi-round36-original-classic", "mvi-round30-public-shadow", "mvi-round40-private-data"],
                         "timing_policy": "1.5*(load+first_query+max_other_normal_query*images)+60, ceil30",
                         "joint_public_gate_required": True, "private_execution_eligible": False, "retries": 0}
    for lane in configs:
        cfg = configs[lane]
        cfg["overlap_hold_usd"] = configs["native" if lane == "legacy" else "legacy"]["budget_usd"] + 1
        path = Path("configs/experiments/modal/round38-" + lane + "-shadow-v1.json")
        assert not (ROOT / ("round38-" + lane + "-shadow") / "launch.json").exists()
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"path": str(path), "budget_usd": cfg["budget_usd"], "seconds": cfg["seconds"]}))


if __name__ == "__main__":
    main()
