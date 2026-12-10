"""Exact PRO cache replay and fixed-threshold native error attribution."""

from __future__ import annotations

import json
from pathlib import Path

import modal_baseline as baseline
from modal_round9_common import parent_maps, parent_records


def score_records(records, names, load_maps, payload, cat):
    import cv2
    import numpy as np
    from modal_layer_diagnostics import add_diagnostic, empty_counts, finish_diagnostic
    from modal_pca_native_fusion import accumulators, finish
    from PIL import Image

    from inspector.models.base import postprocess_map
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    assert [r["id"] for r in records] == payload["public_order"][cat]
    acc = {n: accumulators(records) for n in names}
    groups = ("normal_regular", "normal_shift", "anomalous_regular", "anomalous_shift", "normal_all", "anomalous_all")
    diagnostic = {n: {g: empty_counts() for g in groups} for n in names}
    expected = {r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"}
    for i, row in enumerate(records):
        size = tuple(row["native"])
        if row["mask"]:
            if hash_file(Path(row["mask"])) != expected[row["id"]]["mask_sha256"]:
                raise ValueError("GT SHA differs")
            with Image.open(row["mask"]) as image:
                truth = np.asarray(image.convert("L")) > 0
            if not truth.any() or not row["label"]:
                raise ValueError("anomalous GT/label mismatch")
            distance = cv2.distanceTransform((~truth).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            label = "anomalous"
        else:
            if row["label"]:
                raise ValueError("anomalous sample missing mask")
            truth = np.zeros((size[1], size[0]), bool)
            distance, label = None, "normal"
        subset = "regular" if row["id"].endswith("_regular.png") else "shift"
        maps = load_maps(row)
        if set(maps) != set(names):
            raise ValueError("unexpected diagnostic arm")
        for n, q in maps.items():
            native = postprocess_map(q, input_size=size, native_size=size, sigma=0.0)
            if native.shape != truth.shape or not np.isfinite(native).all():
                raise ValueError("native map differs")
            for s in ("all", subset):
                acc[n][s].add(native, truth)
            for g in (label + "_" + subset, label + "_all"):
                add_diagnostic(diagnostic[n][g], native, truth, distance, threshold=1.0)
        if i % 40 == 0:
            print(f"{cat}: fixed layer/control metrics+diagnostics {i + 1}/{len(records)}", flush=True)
    return {"aupro_005": {n: finish(a) for n, a in acc.items()},
            "diagnostics": {n: {g: finish_diagnostic(c) for g, c in rows.items()} for n, rows in diagnostic.items()},
            "public_images": len(records),
            "diagnostic_scope": "Native fixed normalized score>=1, label-privileged attribution; no deployed masks or F1/threshold selection"}


def replay(cat, payload, directory):
    baseline.data.reload()
    root, inference = parent_records(cat, "test_public", payload)
    names = ("pointwise", "contextual", "pca")
    result = score_records(inference["records"], names, lambda row: parent_maps(root, row, names), payload, cat)
    expected = payload["parent_r33"]["metrics"][cat]["aupro_005"]
    errors = {n: {s: abs(result["aupro_005"][n][s] - expected[n][s]) for s in ("all", "regular", "shift")} for n in names}
    if max(v for r in errors.values() for v in r.values()) > 1e-10:
        raise ValueError("R33 cache metric replay failed")
    result.update(passed=True, metric_replay_errors=errors, new_public_predictions=0, public_rgb_opened=0)
    baseline.write_json(Path(directory) / cat / "replay.json", result)
    baseline.results.commit()
    return {"passed": True}


def evaluate(cat, payload, directory):
    import numpy as np
    from modal_head_common import verified

    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    folder = Path(directory) / cat
    rows = json.loads((folder / "inference.json").read_text())["records"]
    names = payload["contract"]["arms"]

    def load(row):
        path = Path(directory) / row["path"]
        if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
            raise ValueError("new PCA map changed")
        with np.load(path, allow_pickle=False) as z:
            return {n: z[n].copy() for n in z.files}

    result = score_records(rows, names, load, payload, cat)
    anchor = payload["pca_reference"]["categories"][cat]["expected_pca_aupro_005"]
    if any(abs(result["aupro_005"]["anchor64_s0"][s] - anchor[s]) > 1e-10 for s in ("all", "regular", "shift")):
        raise ValueError("R34 anchor metric replay failed")
    replay_path = Path("/results" + payload["replay_directory"]) / cat / "replay.json"
    if hash_file(replay_path) != payload["replay_receipt_sha256"][cat]:
        raise ValueError("R34a replay receipt changed")
    old = json.loads(replay_path.read_text())
    for n in payload["contract"]["cached_arms"]:
        result["aupro_005"][n] = old["aupro_005"][n]
        result["diagnostics"][n] = old["diagnostics"][n]
    result.update(pca_anchor_replay_passed=True, cached_decoder_metrics_reused_after_exact_replay=True)
    baseline.write_json(folder / "evaluation.json", result)
    baseline.results.commit()
    return result
