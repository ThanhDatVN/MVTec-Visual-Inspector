"""Replicate the paired objective and global complement without choosing a seed."""
from __future__ import annotations

import math
from pathlib import Path

from modal_pca_native_fusion_report import decision

ARMS = ("current", "pca_tail", "std", "hm", "mining_tail", "max3", "complement", "complement_f16")


def calibrate(p, directory):
    import modal_baseline as baseline
    from modal_round14_common import read, sha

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
    import cv2
    import modal_baseline as baseline
    import numpy as np
    from modal_pca_native_fusion import accumulators, finish
    from modal_round14_common import read, sha
    from modal_round16_scoring import array, reference
    from modal_tail_calibration import fusion
    from PIL import Image

    from inspector.models.base import postprocess_map

    cat, seed = task
    cv2.setNumThreads(4)
    assert all(read(Path(directory) / c / "calibration.json")["passed"] for c in p["all_categories"])
    tails = read(Path(directory) / ("seed" + str(seed)) / cat / "calibration.json")["tails"]
    root, ref = reference(p)
    records = ref["categories"][cat]["public"]
    heads = read(Path(directory) / cat / "inference.json")
    assert [r["id"] for r in records] == [r["id"] for r in heads["records"]]
    head_rows = {r["id"]: r for r in heads["records"]}
    fields = {"mean_" + method: f"mean_{method}_s{seed}" for method in ("std", "hm")}
    entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
    data_root = Path(p["data_root"]) / cat / "data"
    acc = {n: accumulators(records) for n in ARMS}
    counts = {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")}
    for row in records:
        base, pca = [array(root, row, field) for field in ("base", "pca")]
        std, hm = [array(Path(directory), head_rows[row["id"]], fields[n]) for n in ("mean_std", "mean_hm")]
        mapped = (hm - tails["mean_hm"]["q95"]) / tails["mean_hm"]["width"]
        cp, recipe = np.clip(pca - 1, 0, 3), p["selected_recipe"]
        bonus = np.clip(mapped, 0, recipe["tail_clip"])
        combined = cp + bonus if recipe["operation"] == "sum" else np.maximum(cp, bonus)
        values = {"current": array(root, row, "current"), "pca_tail": fusion(base, pca, tail=tails["pca"]),
                  "std": std, "hm": hm, "mining_tail": fusion(base, hm, tail=tails["mean_hm"]),
                  "max3": base + .1 * np.maximum(cp, np.clip(mapped, 0, 3)) * (base >= 1),
                  "complement": base + .1 * combined * (base >= 1)}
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
            if name == "max3":
                native = native.astype(np.float16).astype(np.float32)
                assert np.isfinite(native).all()
            quantized = native.astype(np.float16).astype(np.float32) if name == "complement" else None
            assert quantized is None or np.isfinite(quantized).all()
            for subset in members:
                acc[name][subset].add(native, truth)
                if quantized is not None:
                    acc["complement_f16"][subset].add(quantized, truth)
        binary = row["binary"]
        path = root / binary["path"]
        assert sha(path) == binary["sha256"]
        with Image.open(path) as im:
            mask = np.asarray(im) > 0
        assert mask.shape == truth.shape
        alarm, label = bool(mask.any()), bool(row["label"])
        numbers = [np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth),
                   alarm and label, alarm and not label, not alarm and label, not alarm and not label]
        for subset in members:
            counts[subset] += numbers
    metrics = {n: finish(a) for n, a in acc.items()}
    for control in ("current", "pca_tail"):
        assert max(abs(metrics[control][s] - p["expected_controls"][cat][control][s]) for s in ("all", "regular", "shift")) <= 1e-10
    for subset, count in counts.items():
        expected = ref["categories"][cat]["mask_metrics"][subset]
        assert count.tolist() == expected["pixel_counts"] + expected["image_counts"]
    result = {"passed": True, "aupro_005": metrics, "images": len(records), "ids": [r["id"] for r in records],
              "mask_reference_equal": True, "seed": seed}
    baseline.write_json(Path(directory) / ("seed" + str(seed)) / cat / "evaluation.json", result)
    baseline.results.commit()
    return result


def verdict(rows, cfg):
    assert set(rows) == set(cfg["categories"])
    for row in rows.values():
        assert set(row["aupro_005"]) == set(ARMS)
        assert all(set(values) == {"all", "regular", "shift"} and all(math.isfinite(v) and 0 <= v <= 1 for v in values.values())
                   for values in row["aupro_005"].values())
    gates = {}
    for name, control, candidate in (("primary", "current", "complement_f16"), ("pca_tail", "pca_tail", "complement_f16"),
                                     ("retained_gain", "mining_tail", "complement_f16"), ("max3", "max3", "complement_f16"),
                                     ("objective", "std", "hm")):
        pairs = {cat: {"control": r["aupro_005"][control], "candidate": r["aupro_005"][candidate]} for cat, r in rows.items()}
        gates[name] = decision({"replay_passed": True, "categories": pairs}, {"categories": cfg["categories"], "decision": cfg["decisions"][name]})
    error = max(abs(r["aupro_005"]["complement"][s] - r["aupro_005"]["complement_f16"][s]) for r in rows.values() for s in ("all", "regular", "shift"))
    return {"passed": all(g["passes_fusion_pilot"] for g in gates.values()) and all(r["mask_reference_equal"] for r in rows.values())
                      and error <= cfg["quantization_max_absolute_metric_error"],
            "gates": gates, "quantization_max_absolute_metric_error": error}
