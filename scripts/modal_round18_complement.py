"""Global two-supplier composition; locked primary and two mechanism diagnostics."""
from __future__ import annotations

import math
from pathlib import Path

from modal_pca_native_fusion_report import decision
from modal_tail_calibration import fusion, normal_tail

ARMS = ("current", "mining_tail", "pca_tail", "complement", "complement_f16", "tail_union", "joint_tail")


def head(cat, split, p):
    from modal_round14_common import sha
    from modal_round16_scoring import head_metadata

    directory = "/results" + p["query_directory"]
    if cat not in p["known_categories"]:
        name = "normal.json" if split == "validation" else "inference.json"
        assert sha(Path(directory) / cat / name) == p["recovery_parent"]["queries"][cat][name]
    return head_metadata(cat, split, p, directory)


def calibrate(p, directory):
    import modal_baseline as baseline
    import numpy as np
    from modal_round7_nn import calibration
    from modal_round14_common import read, sha
    from modal_round16_scoring import array, reference

    root, ref = reference(p)
    for cat in p["contract"]["categories"]:
        old_path = Path("/results" + p["parent"]["directory"]) / cat / "calibration.json"
        assert sha(old_path) == p["parent"]["calibration_sha256"][cat]
        tails = read(old_path)["tails"]
        head_root, heads, fields = head(cat, "validation", p)
        old_rows = {r["id"]: r for r in heads["records"]}
        records = ref["categories"][cat]["normal"]
        assert [r["id"] for r in records] == [r["id"] for r in heads["records"]]
        maps = {}
        for row in records:
            hm = (array(head_root, old_rows[row["id"]], fields["mean_hm"]) / heads["p95"][fields["mean_hm"]]).astype(np.float32)
            maps[row["id"]] = np.maximum(array(root, row, "pca"), hm)
        p95 = calibration([maps[r["id"]] for r in records], records)
        joint = normal_tail(records, lambda row, maps=maps, p95=p95: (maps[row["id"]] / p95).astype(np.float32))
        assert abs(joint["q95"] - 1) <= .001
        baseline.write_json(Path(directory) / cat / "calibration.json", {"passed": True, "tails": tails, "joint_p95": p95,
                            "joint_tail": joint, "public_arrays_opened": 0, "public_gt_opened": 0})
    baseline.results.commit()
    return {"passed": True, "public_arrays_opened": 0, "public_gt_opened": 0}


def score(cat, p, directory):
    import cv2
    import modal_baseline as baseline
    import numpy as np
    from modal_pca_native_fusion import accumulators, finish
    from modal_round14_common import read, sha
    from modal_round16_scoring import array, reference
    from PIL import Image

    from inspector.models.base import postprocess_map

    cv2.setNumThreads(4)
    cfg = p["contract"]
    assert all(read(Path(directory) / c / "calibration.json")["passed"] for c in cfg["categories"])
    cal = read(Path(directory) / cat / "calibration.json")
    root, ref = reference(p)
    records = ref["categories"][cat]["public"]
    head_root, heads, fields = head(cat, "test_public", p)
    assert [r["id"] for r in records] == [r["id"] for r in heads["records"]]
    head_rows = {r["id"]: r for r in heads["records"]}
    entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
    data_root = Path(p["known_data_root"] if cat in p["known_categories"] else p["data_root"]) / cat / "data"
    acc = {n: accumulators(records) for n in ARMS}
    tails = cal["tails"]
    for i, row in enumerate(records):
        base, pca = [array(root, row, field) for field in ("base", "pca")]
        hm = array(head_root, head_rows[row["id"]], fields["mean_hm"])
        old_pca = np.clip(pca - 1, 0, 3)
        mining_bonus = np.clip((hm - tails["mean_hm"]["q95"]) / tails["mean_hm"]["width"], 0, 3)
        pca_bonus = np.clip((pca - tails["pca"]["q95"]) / tails["pca"]["width"], 0, 3)
        values = {"current": array(root, row, "current"), "mining_tail": fusion(base, hm, tail=tails["mean_hm"]),
                  "pca_tail": fusion(base, pca, tail=tails["pca"]),
                  "complement": base + .1 * np.maximum(old_pca, mining_bonus) * (base >= 1),
                  "tail_union": base + .1 * np.maximum(pca_bonus, mining_bonus) * (base >= 1),
                  "joint_tail": fusion(base, (np.maximum(pca, hm) / cal["joint_p95"]).astype(np.float32), tail=cal["joint_tail"])}
        assert np.all(values["complement"] >= values["current"]) and np.all(values["complement"] >= values["mining_tail"])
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
            quantized = native.astype(np.float16).astype(np.float32) if name == "complement" else None
            assert quantized is None or np.isfinite(quantized).all()
            for subset in members:
                acc[name][subset].add(native, truth)
                if quantized is not None:
                    acc["complement_f16"][subset].add(quantized, truth)
        if i % 40 == 0:
            print(f"{cat}: fixed complement {i + 1}/{len(records)}", flush=True)
    control_names = ("current", "mining_tail", "pca_tail")
    metrics = {n: finish(acc[n]) for n in control_names}
    parent = p["parent"]["metrics"][cat]
    mapping = {"current": "current", "mining_tail": "hm_tail", "pca_tail": "pca_tail"}
    errors = {n: {s: abs(metrics[n][s] - parent[mapping[n]][s]) for s in ("all", "regular", "shift")} for n in control_names}
    assert max(v for values in errors.values() for v in values.values()) <= 1e-10
    metrics.update({n: finish(acc[n]) for n in ARMS if n not in control_names})
    result = {"passed": True, "aupro_005": metrics, "control_absolute_errors": errors,
              "images": len(records), "ids": [r["id"] for r in records], "mask_changes": False}
    baseline.write_json(Path(directory) / cat / "evaluation.json", result)
    baseline.results.commit()
    return result


def verdict(rows, cfg):
    assert set(rows) == set(cfg["categories"])
    for row in rows.values():
        assert set(row["aupro_005"]) == set(ARMS)
        assert all(set(values) == {"all", "regular", "shift"} and all(math.isfinite(v) and 0 <= v <= 1 for v in values.values())
                   for values in row["aupro_005"].values())
    gates = {}
    for control, rule in cfg["decisions"].items():
        pairs = {cat: {"control": r["aupro_005"][control], "candidate": r["aupro_005"]["complement_f16"]} for cat, r in rows.items()}
        gates[control] = decision({"replay_passed": True, "categories": pairs}, {"categories": cfg["categories"], "decision": rule})
    error = max(abs(r["aupro_005"]["complement"][s] - r["aupro_005"]["complement_f16"][s]) for r in rows.values() for s in ("all", "regular", "shift"))
    return {"passed": all(g["passes_fusion_pilot"] for g in gates.values()) and error <= cfg["quantization_max_absolute_metric_error"],
            "gates": gates, "quantization_max_absolute_metric_error": error, "deployment_eligible_arm": "complement_f16"}
