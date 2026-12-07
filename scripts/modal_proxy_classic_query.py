"""Combined classic inference with the frozen native-only arithmetic proxy."""
from __future__ import annotations

from pathlib import Path


def compute(cat, p, directory):
    import os
    import time

    import modal_baseline as baseline
    import numpy as np
    import torch
    from modal_component_models import classic_models
    from modal_deployment_equivalence import compare_base
    from modal_full_models import category_index, classic_predict
    from modal_head_common import fingerprint, save_npz, verified
    from modal_round14_common import read, sha
    from modal_round16_scoring import array
    from PIL import Image

    from inspector.data.transforms import load_image

    os.chdir("/workspace")
    baseline.data.reload()
    phase = p["contract"]["phase"]
    assert phase in ("validation", "test_public", "private")
    if phase == "private":
        assert p["private_permit"]["passed"]
    root, index = category_index(p["bundles"]["classic"], cat)
    records = p["records"][cat] if phase == "private" else index["records"][phase]
    if phase == "validation":
        records = records[:3]
    inputs = ({r["id"]: r for r in records} if phase == "private" else {r["path"]: r for r in p["files"][cat]})
    tick = time.perf_counter()
    models = classic_models(p["bundles"]["classic"], cat)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - tick
    output, checks, timings = [], [], []
    for i, row in enumerate([*records, records[0]] if phase == "validation" else records):
        tick = time.perf_counter()
        identity, native = row["id"], row["native"]
        digest = inputs[identity]["input_sha256" if phase == "private" else "sha256"]
        key = fingerprint({"model": p["model_identity"], "id": identity, "input_sha256": digest})
        suffix = fingerprint(identity)[:24]
        rel = cat + "/maps/" + suffix + ".npz"
        path = Path(directory) / rel
        marker = Path(directory) / cat / "image-checkpoints" / (suffix + ".json")
        repeat = phase == "validation" and i == len(records)
        if marker.exists() and phase != "validation":
            saved = read(marker)
            assert saved["key"] == key and saved["validated"] and verified(path, key) and sha(path) == saved["sha256"]
            assert sha(Path(directory) / saved["binary"]["path"]) == saved["binary"]["sha256"]
        else:
            rgb = Path(p["data_root"]) / identity
            assert sha(rgb) == digest
            image = load_image(rgb)
            assert [image.shape[1], image.shape[0]] == native
            value, mask = classic_predict(*models, image)
            assert value.dtype == np.float32 and value.shape == (native[1] // 4, native[0] // 4) and np.isfinite(value).all()
            fields = {"base": value}
            check = None
            if phase != "private":
                fields["original_base"] = array(root, row, "base")
                check = compare_base(value, fields["original_base"], native)
                assert check["relative_rms"] <= 1e-5 and check["native_float16_maximum_ulp"] <= 1, str(check)
                assert phase != "validation" or check["fusion_gate_changed_pixels"] == 0, str(check)
            rel_mask = cat + "/masks/" + suffix + ".png"
            mask_path = Path(directory) / rel_mask
            if repeat:
                assert verified(path, key)
                with np.load(path, allow_pickle=False) as z:
                    assert np.array_equal(z["base"], value)
                with Image.open(mask_path) as previous:
                    assert np.array_equal(np.asarray(previous) > 0, mask)
            else:
                if phase == "test_public":
                    binary = row["binary"]
                    assert sha(root / binary["path"]) == binary["sha256"]
                    with Image.open(root / binary["path"]) as original:
                        assert np.array_equal(np.asarray(original) > 0, mask), identity + ": strong mask pixels differ"
                save_npz(path, fields, key)
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(mask_path)
                with Image.open(mask_path) as restored:
                    assert np.array_equal(np.asarray(restored) > 0, mask)
                saved = {"id": identity, "native": native, "path": rel, "key": key, "sha256": sha(path), "validated": True,
                         "input_sha256": digest, "binary": {"path": rel_mask, "sha256": sha(mask_path)}, "check": check}
                baseline.write_json(marker, saved)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - tick)
        if not repeat:
            output.append(saved)
            if saved["check"] is not None:
                checks.append({"id": identity, **saved["check"]})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 40 == 0:
            print(f"{cat}: proxy classic {phase} {i + 1}/{len(records)}", flush=True)
    result = {"passed": True, "records": output, "images": len(output), "load_seconds": load_seconds,
              "query_seconds": timings, "checks": checks, "model_identity": p["model_identity"], "phase": phase,
              "historical_1e7_gate_passed": all(r["historical_1e7_gate_passed"] for r in checks),
              "warm_repeat_bit_equal": phase == "validation", "strong_mask_pixels_preserved": phase == "test_public",
              "private_gt_opened": 0, "private_quality_evaluated": False}
    baseline.write_json(Path(directory) / cat / "query.json", result)
    baseline.results.commit()
    return {"passed": True, "images": len(output), "query_metadata_sha256": sha(Path(directory) / cat / "query.json")}
