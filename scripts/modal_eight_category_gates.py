"""Fixed full-coverage contrasts; known-category wins cannot hide extension failure."""
from __future__ import annotations

import math

from modal_pca_native_fusion_report import decision


def evaluate(rows, cfg, *, operational_passed):
    subsets = ("all", "regular", "shift")
    names = {"current", "pca_tail", "std", "hm", "std_tail", "hm_tail", "hm_tail_f16"}
    if set(rows) != set(cfg["all_categories"]):
        raise ValueError("all eight categories required")
    for row in rows.values():
        if set(row["aupro_005"]) != names:
            raise ValueError("all locked arms required")
        for values in row["aupro_005"].values():
            if set(values) != set(subsets) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
                raise ValueError("finite complete metric table required")
    gates = {}
    for name, control, candidate, cats in (
        ("primary", "current", "hm_tail_f16", cfg["all_categories"]),
        ("extension_objective", "std", "hm", cfg["categories"]),
        ("supplier_at_tail", "pca_tail", "hm_tail_f16", cfg["all_categories"]),
    ):
        pairs = {c: {"control": rows[c]["aupro_005"][control], "candidate": rows[c]["aupro_005"][candidate]} for c in cats}
        gates[name] = decision({"replay_passed": operational_passed, "categories": pairs},
                               {"categories": cats, "decision": cfg["decisions"][name]})
    quantization = max(abs(r["aupro_005"]["hm_tail"][s] - r["aupro_005"]["hm_tail_f16"][s]) for r in rows.values() for s in subsets)
    masks = all(r["mask_reference_equal"] for r in rows.values())
    return {"gates": gates, "quantization_max_absolute_metric_error": quantization,
            "quantization_passed": quantization <= cfg["quantization_max_absolute_metric_error"], "masks_preserved": masks,
            "passed": operational_passed and all(g["passes_fusion_pilot"] for g in gates.values()) and masks
                      and quantization <= cfg["quantization_max_absolute_metric_error"]}
