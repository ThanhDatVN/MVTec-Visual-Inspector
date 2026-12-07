"""Finite global composition choices, all with the same source maps and normals."""
from __future__ import annotations

import math
from pathlib import Path

from modal_pca_native_fusion_report import decision


def select(rows, cfg, *, validated_max3):
    assert set(rows) == set(cfg["categories"])
    names = {"current", "mining_tail", "pca_tail", "max3"} | {n + suffix for n in cfg["variants"] for suffix in ("", "_f16")}
    for row in rows.values():
        assert set(row["aupro_005"]) == names
        assert all(set(values) == {"all", "regular", "shift"} and all(math.isfinite(v) and 0 <= v <= 1 for v in values.values())
                   for values in row["aupro_005"].values())
    choices = {}
    for name in cfg["variants"]:
        gates = {}
        for control, rule in cfg["decisions"].items():
            pairs = {cat: {"control": r["aupro_005"][control], "candidate": r["aupro_005"][name + "_f16"]} for cat, r in rows.items()}
            gates[control] = decision({"replay_passed": True, "categories": pairs}, {"categories": cfg["categories"], "decision": rule})
        error = max(abs(r["aupro_005"][name][s] - r["aupro_005"][name + "_f16"][s]) for r in rows.values() for s in ("all", "regular", "shift"))
        choices[name] = {"passed": all(g["passes_fusion_pilot"] for g in gates.values()) and error <= cfg["quantization_max_absolute_metric_error"],
                         "gates": gates, "quantization_max_absolute_metric_error": error}
    eligible = [n for n, r in choices.items() if r["passed"]]
    winner = max(eligible, key=lambda n: (choices[n]["gates"]["current"]["means"]["all"]["candidate"],
                                         -cfg["preference_if_exact_tie"].index(n))) if eligible else ("max3" if validated_max3 else None)
    recipe = {"operation": "max", "tail_clip": 3} if winner == "max3" else cfg["variants"].get(winner)
    return {"passed": winner is not None, "winner": winner, "selected_recipe": recipe, "choices": choices,
            "new_candidates_passed": bool(eligible), "retained_validated_control": winner == "max3",
            "deployment_seed": 0, "category_or_seed_switching": False}


def score(cat, p, directory):
    import cv2
    import modal_baseline as baseline
    import numpy as np
    from modal_pca_native_fusion import accumulators, finish
    from modal_round14_common import read, sha
    from modal_round16_scoring import array, reference
    from modal_round18_complement import head
    from modal_tail_calibration import fusion
    from PIL import Image

    from inspector.models.base import postprocess_map

    cv2.setNumThreads(4)
    cfg = p["contract"]
    assert all(read(Path(directory) / c / "calibration.json")["passed"] for c in cfg["categories"])
    tails = read(Path(directory) / cat / "calibration.json")["tails"]
    root, ref = reference(p)
    records = ref["categories"][cat]["public"]
    head_root, heads, fields = head(cat, "test_public", p)
    assert [r["id"] for r in records] == [r["id"] for r in heads["records"]]
    head_rows = {r["id"]: r for r in heads["records"]}
    names = ("current", "mining_tail", "pca_tail", *[n + suffix for n in cfg["variants"] for suffix in ("", "_f16")])
    acc = {n: accumulators(records) for n in names}
    entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
    data_root = Path(p["known_data_root"] if cat in p["known_categories"] else p["data_root"]) / cat / "data"
    for i, row in enumerate(records):
        base, pca = [array(root, row, field) for field in ("base", "pca")]
        hm = array(head_root, head_rows[row["id"]], fields["mean_hm"])
        cp = np.clip(pca - 1, 0, 3)
        ht = (hm - tails["mean_hm"]["q95"]) / tails["mean_hm"]["width"]
        values = {"current": array(root, row, "current"), "mining_tail": fusion(base, hm, tail=tails["mean_hm"]),
                  "pca_tail": fusion(base, pca, tail=tails["pca"])}
        for name, recipe in cfg["variants"].items():
            bonus = np.clip(ht, 0, recipe["tail_clip"])
            combined = cp + bonus if recipe["operation"] == "sum" else np.maximum(cp, bonus)
            values[name] = base + .1 * combined * (base >= 1)
        entry, size = entries[row["id"]], tuple(row["native"])
        if entry["mask"]:
            path = data_root / entry["mask"]
            assert sha(path) == entry["mask_sha256"]
            with Image.open(path) as im:
                truth = np.asarray(im.convert("L")) > 0
        else:
            truth = np.zeros((size[1], size[0]), bool)
        members = ("all", "regular" if row["id"].endswith("_regular.png") else "shift")
        for name, value in values.items():
            native = postprocess_map(value, input_size=size, native_size=size, sigma=0.)
            assert np.isfinite(native).all() and native.shape == truth.shape
            quantized = native.astype(np.float16).astype(np.float32) if name in cfg["variants"] else None
            assert quantized is None or np.isfinite(quantized).all()
            for subset in members:
                acc[name][subset].add(native, truth)
                if quantized is not None:
                    acc[name + "_f16"][subset].add(quantized, truth)
        if i % 40 == 0:
            print(f"{cat}: fixed composition family {i + 1}/{len(records)}", flush=True)
    metrics = {n: finish(a) for n, a in acc.items()}
    mapping = {"current": "current", "mining_tail": "hm_tail", "pca_tail": "pca_tail"}
    errors = {n: {s: abs(metrics[n][s] - p["parent"]["metrics"][cat][old][s]) for s in ("all", "regular", "shift")} for n, old in mapping.items()}
    assert max(v for values in errors.values() for v in values.values()) <= 1e-10
    metrics["max3"] = p["family_parent"]["max3_metrics"][cat]
    result = {"passed": True, "aupro_005": metrics, "control_absolute_errors": errors,
              "images": len(records), "ids": [r["id"] for r in records], "mask_changes": False}
    baseline.write_json(Path(directory) / cat / "evaluation.json", result)
    baseline.results.commit()
    return result
