"""Seed-specific views of frozen scoring; no expert or seed selection."""
from __future__ import annotations

from pathlib import Path

import modal_baseline as baseline
import modal_round16_scoring as scoring
from modal_round14_common import read, sha


def calibrate(p, directory):
    parent = Path("/results" + p["reference_parent"]["directory"])
    for cat in p["all_categories"]:
        normal = read(Path(directory) / cat / "normal.json")
        assert normal["passed"] and set(normal["p95"]) == {f"mean_{method}_s{seed}" for method in ("std", "hm") for seed in (1, 2)}
        source = parent / cat / "calibration.json"
        assert sha(source) == p["reference_parent"]["calibration_sha256"][cat]
        pca = read(source)["tails"]["pca"]
        baseline.write_json(Path(directory) / cat / "calibration.json", {"passed": True, "tails": normal["tails"], "public_gt_opened": 0})
        for seed in (1, 2):
            tails = {"pca": pca, **{"mean_" + method: normal["tails"][f"mean_{method}_s{seed}"] for method in ("std", "hm")}}
            baseline.write_json(Path(directory) / ("seed" + str(seed)) / cat / "calibration.json",
                                {"passed": True, "tails": tails, "public_gt_opened": 0})
    baseline.results.commit()
    return {"passed": True, "public_gt_opened": 0}


def score(task, p, directory):
    cat, seed = task
    original = scoring.head_metadata

    def frozen_head(category, split, payload, _directory):
        root, heads, _ = original(category, split, payload, directory)
        return root, heads, {"mean_" + method: f"mean_{method}_s{seed}" for method in ("std", "hm")}

    scoring.head_metadata = frozen_head
    try:
        return scoring.score(cat, "score", p, str(Path(directory) / ("seed" + str(seed))))
    finally:
        scoring.head_metadata = original
