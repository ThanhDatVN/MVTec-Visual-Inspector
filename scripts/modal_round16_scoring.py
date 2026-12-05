"""Native all-eight calibration, fixed historical replay and mask-preserving score."""
from __future__ import annotations

import tarfile
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import verified
from modal_round14_common import read, sha


def reference(p):
    bundle = Path("/results" + p["reference_transfer"]["remote_directory"])
    assert sha(bundle / "reference.json") == p["reference_transfer"]["reference_sha256"]
    return bundle / "extracted", read(bundle / "reference.json")


def array(root, row, field):
    import numpy as np

    path = root / row["path"]
    assert sha(path) == row["sha256"] and verified(path, row["key"])
    with np.load(path, allow_pickle=False) as z:
        value = z[field].copy()
    assert value.dtype == np.float32 and np.isfinite(value).all()
    return value


def head_metadata(cat, split, p, directory):
    name = "normal.json" if split == "validation" else "inference.json"
    if cat in p["known_categories"]:
        info = p["known_heads"]
        root = Path("/results" + info["directory"])
        assert sha(root / cat / name) == info["sha256"][cat][name]
        fields = {n: n + "_s0" for n in ("mean_std", "mean_hm")}
    else:
        root, fields = Path(directory), {n: n for n in ("mean_std", "mean_hm")}
    return root, read(root / cat / name), fields


def calibrate(p, directory):
    import numpy as np
    from modal_tail_calibration import normal_tail

    bundle = Path("/results" + p["reference_transfer"]["remote_directory"])
    out, ref = reference(p)
    selected = {r["path"]: r for r in ref["files"] if "/banks/" not in r["path"]}
    for archive in p["reference_transfer"]["archives"]:
        path = bundle / archive["filename"]
        assert sha(path) == archive["sha256"]
        expected = {n for n in selected if n.startswith(archive["category"] + "/")}
        with tarfile.open(path) as tar:
            members = tar.getmembers()
            assert {m.name for m in members} == expected and all(m.isfile() for m in members)
            tar.extractall(out, filter="data")
    assert all(sha(out / n) == r["sha256"] for n, r in selected.items())
    rows = {}
    for cat in p["all_categories"]:
        source = ref["categories"][cat]
        root, heads, fields = head_metadata(cat, "validation", p, directory)
        assert heads["passed"] and [r["id"] for r in heads["records"]] == [r["id"] for r in source["normal"]]
        stats = {"pca": normal_tail(source["normal"], lambda row: array(out, row, "pca"))}
        if cat not in p["known_categories"]:
            stats.update(heads["tails"])
        else:
            for name, field in fields.items():
                stats[name] = normal_tail(heads["records"], lambda row, field=field, root=root, heads=heads: (array(root, row, field) / heads["p95"][field]).astype(np.float32))
            expected = p["known_tail"][cat]["mining"]
            assert max(abs(stats["mean_hm"][k] - expected[k]) for k in ("q95", "q99")) <= 1e-6
        assert all(abs(v["q95"] - 1) <= .001 and v["q99"] > v["q95"] > 0 for v in stats.values())
        result = {"passed": True, "tails": stats, "normal_ids": [r["id"] for r in heads["records"]],
                  "public_gt_opened": 0, "public_rgb_opened": 0}
        baseline.write_json(Path(directory) / cat / "calibration.json", result)
        rows[cat] = {"passed": True}
    baseline.results.commit()
    return {"passed": True, "categories": rows, "reference_files_verified": len(selected)}


def score(cat, mode, p, directory):
    import cv2
    import numpy as np
    from modal_pca_native_fusion import accumulators, finish
    from modal_tail_calibration import fusion
    from PIL import Image

    from inspector.models.base import postprocess_map

    cv2.setNumThreads(4)
    assert all(read(Path(directory) / c / "calibration.json")["passed"] for c in p["all_categories"])
    if mode == "score":
        assert all(read(Path(directory) / c / "replay.json")["passed"] for c in p["known_categories"])
    root, ref = reference(p)
    source = ref["categories"][cat]
    records = source["public"]
    head_root, heads, fields = head_metadata(cat, "test_public", p, directory)
    head_rows = {r["id"]: r for r in heads["records"]}
    assert [r["id"] for r in records] == [r["id"] for r in heads["records"]]
    tails = read(Path(directory) / cat / "calibration.json")["tails"]
    names = ("current", "std", "hm", "hm_tail") if mode == "replay" else ("current", "pca_tail", "std", "hm", "std_tail", "hm_tail", "hm_tail_f16")
    acc = {n: accumulators(records) for n in names}
    counts = {s: np.zeros(7, np.int64) for s in ("all", "regular", "shift")}
    entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
    data_root = Path(p["known_data_root"] if cat in p["known_categories"] else p["data_root"]) / cat / "data"
    support = {"quarter_pixels": 0, "b_active": 0, "mining_bonus_active": 0}
    for i, row in enumerate(records):
        old = head_rows[row["id"]]
        assert old["native"] == row["native"] and old["label"] == row["label"]
        base = array(root, row, "base")
        std, hm = [array(head_root, old, fields[n]) for n in ("mean_std", "mean_hm")]
        values = {"current": array(root, row, "current"), "std": std, "hm": hm,
                  "hm_tail": fusion(base, hm, tail=tails["mean_hm"])}
        if mode == "score":
            values.update(pca_tail=fusion(base, array(root, row, "pca"), tail=tails["pca"]),
                          std_tail=fusion(base, std, tail=tails["mean_std"]))
        entry = entries[row["id"]]
        size = tuple(row["native"])
        if entry["mask"]:
            path = data_root / entry["mask"]
            assert sha(path) == entry["mask_sha256"]
            with Image.open(path) as image:
                truth = np.asarray(image.convert("L")) > 0
        else:
            truth = np.zeros((size[1], size[0]), dtype=bool)
        members = ("all", "regular" if row["id"].endswith("_regular.png") else "shift")
        for name, value in values.items():
            native = postprocess_map(value, input_size=size, native_size=size, sigma=0.)
            assert native.shape == truth.shape and np.isfinite(native).all()
            converted = native.astype(np.float16).astype(np.float32) if name == "hm_tail" and mode == "score" else None
            if converted is not None:
                assert np.isfinite(converted).all()
            for subset in members:
                acc[name][subset].add(native, truth)
                if converted is not None:
                    acc["hm_tail_f16"][subset].add(converted, truth)
        if mode == "score":
            binary = row["binary"]
            path = root / binary["path"]
            assert sha(path) == binary["sha256"]
            with Image.open(path) as image:
                mask = np.asarray(image) > 0
            assert mask.shape == truth.shape
            alarm, label = bool(mask.any()), bool(row["label"])
            numbers = [np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth),
                       alarm and label, alarm and not label, not alarm and label, not alarm and not label]
            for subset in members:
                counts[subset] += numbers
        support["quarter_pixels"] += base.size
        support["b_active"] += int((base >= 1).sum())
        support["mining_bonus_active"] += int((values["hm_tail"] > base).sum())
        if i % 40 == 0:
            print(f"{cat}/{mode}: native contrasts {i + 1}/{len(records)}", flush=True)
    metrics = {n: finish(a) for n, a in acc.items()}
    current_errors = {s: abs(metrics["current"][s] - source["metrics"][s]) for s in ("all", "regular", "shift")}
    assert max(current_errors.values()) <= 1e-10
    result = {"passed": True, "aupro_005": metrics, "current_absolute_errors": current_errors,
              "images": len(records), "ids": [r["id"] for r in records], "support_diagnostic": support}
    if mode == "replay":
        errors = {s: abs(metrics["hm_tail"][s] - p["known_candidate"][cat][s]) for s in ("all", "regular", "shift")}
        assert max(errors.values()) <= 1e-10
        result.update(known_candidate_absolute_errors=errors, new_category_gt_opened=False)
    else:
        for subset, count in counts.items():
            expected = source["mask_metrics"][subset]
            assert count.tolist() == expected["pixel_counts"] + expected["image_counts"]
        result.update(mask_reference_equal=True, masks=source["mask_metrics"], private_submission=False)
    baseline.write_json(Path(directory) / cat / ("replay.json" if mode == "replay" else "evaluation.json"), result)
    baseline.results.commit()
    return result
