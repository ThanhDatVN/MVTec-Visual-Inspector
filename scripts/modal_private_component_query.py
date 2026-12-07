"""Frozen private component caches; no scoring, fitting, fusion or model selection."""
from __future__ import annotations

from pathlib import Path


def compute(cat, p, directory):
    import os
    import time

    import modal_baseline as baseline
    import numpy as np
    import torch
    from modal_head_common import fingerprint, save_npz, verified
    from modal_round14_common import read, sha
    from modal_split_models import mining_models, mining_predict, pca_models, pca_predict

    from inspector.data.transforms import load_image

    assert p["private_permit"]["passed"] and p["private_permit"]["fusion_export_blocked"]
    os.chdir("/workspace")
    baseline.data.reload()
    lane = p["contract"]["lane"]
    assert lane in ("pca", "mining")
    field = "hm" if lane == "mining" else "pca"
    rows = p["records"][cat]
    assert len(rows) == p["contract"]["images"][cat]
    assert all(Path(r["id"]).parts[:2] in ((cat, "test_private"), (cat, "test_private_mixed")) for r in rows)
    tick = time.perf_counter()
    models = (mining_models if lane == "mining" else pca_models)(p["bundles"], cat, p["sources"])
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - tick
    output, timings, reused = [], [], 0
    for i, row in enumerate(rows):
        identity, native = row["id"], row["native"]
        tick = time.perf_counter()
        key = fingerprint({"model": p["model_identity"], "id": identity, "input_sha256": row["input_sha256"]})
        suffix = fingerprint(identity)[:24]
        rel = cat + "/private-components/" + suffix + ".npz"
        path = Path(directory) / rel
        marker = Path(directory) / cat / "image-checkpoints" / (suffix + ".json")
        if marker.exists():
            saved = read(marker)
            assert saved["validated"] and saved["key"] == key and saved["id"] == identity
            assert verified(path, key) and sha(path) == saved["sha256"]
            reused += 1
        else:
            source = Path(p["data_root"]) / identity
            assert source.stat().st_size == row["bytes"] and sha(source) == row["input_sha256"]
            image = load_image(source)
            assert [image.shape[1], image.shape[0]] == native
            actual = (mining_predict if lane == "mining" else pca_predict)(models, image)
            assert set(actual) == {field}
            value = actual[field]
            assert value.dtype == np.float32 and value.shape == (native[1] // 4, native[0] // 4) and np.isfinite(value).all()
            save_npz(path, actual, key)
            assert verified(path, key)
            saved = {"id": identity, "native": native, "path": rel, "key": key, "sha256": sha(path),
                     "input_sha256": row["input_sha256"], "validated": True}
            baseline.write_json(marker, saved)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - tick)
        output.append(saved)
        if i % 16 == 15:
            baseline.results.commit()
        if i % 64 == 0:
            print(f"{cat}: frozen {lane} private cache {i + 1}/{len(rows)}", flush=True)
    result = {"passed": True, "records": output, "images": len(output), "load_seconds": load_seconds,
              "query_seconds": timings, "optimizer_steps": 0, "private_gt_opened": 0,
              "private_quality_evaluated": False, "fusion_export_blocked": True,
              "model_identity": p["model_identity"], "reused_component_images": reused}
    baseline.write_json(Path(directory) / cat / "query.json", result)
    baseline.results.commit()
    return {"passed": True, "images": len(output), "query_metadata_sha256": sha(Path(directory) / cat / "query.json")}
