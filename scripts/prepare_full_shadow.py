"""Derive reviewable public-inference limits only from closed normal profiles."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from modal_full_protocol import measured_timeout
from modal_round14_common import read, sha
from report_round11 import closed

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("classic", "pca", "mining"), required=True)
    args = parser.parse_args()
    study = "round35-" + args.lane + "-profile"
    folder = ROOT / "reports/studies/modal" / study
    audited, p = closed(study)
    assert audited["result"]["passed"]
    result = audited["result"]["categories"]
    ref = read(ROOT / "artifacts/modal/round16-reference/reference.json")["categories"]
    images = {c: len(ref[c]["public"]) for c in p["contract"]["categories"]}
    seconds = {c: measured_timeout(result[c], images[c], safety=1.5) for c in images}
    controller = sum(seconds.values()) + 600
    launch = read(folder / "launch.json")
    rates = launch["rates"]
    planned = (sum(s + 30 for s in seconds.values()) * rates["gpu"] + (controller + 30) * rates["controller"]) / 3600
    cfg = {"stage": "All-public restored-model shadow inference, no private inputs", "account": p["contract"]["account"],
           "lane": args.lane, "phase": "test_public", "categories": list(images), "images": images,
           "seconds": seconds, "controller_seconds": controller, "budget_usd": math.ceil(planned * 100) / 100,
           "profile_study": study, "profile_result_sha256": sha(folder / "result.json"), "normal_timing_safety": 1.5,
           "maximum_relative_rms": p["contract"]["maximum_relative_rms"],
           "strong_masks": "Every classic public output must match its frozen native mask pixel for pixel",
           "combined_native_float16_metric_tolerance": .003, "combined_scoring_still_required": True,
           "new_fit": False, "optimizer_steps": 0, "private_rgb_opened": 0, "retries": 0}
    assert max(seconds.values()) <= 3600 and controller <= 18000 and sum(images.values()) == 1084
    path = ROOT / "configs/experiments/modal" / ("round30-" + args.lane + "-shadow-v1.json")
    assert not path.exists(), "Do not overwrite a registered protocol"
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"config": str(path.relative_to(ROOT)), "planned_usd": planned, "seconds": seconds,
                      "controller_seconds": controller, "requires_commit_before_launch": True}))


if __name__ == "__main__":
    main()
