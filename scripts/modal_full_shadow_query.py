"""Inference-only public shadow queries with per-image numerical and mask parity."""
from __future__ import annotations

from pathlib import Path


def compute(cat, p, directory):
    import os
    import time

    import modal_baseline as baseline
    import numpy as np
    import psutil
    import torch
    from modal_component_models import classic_models
    from modal_full_models import category_index, classic_predict
    from modal_full_protocol import relative_rms
    from modal_head_common import fingerprint, save_npz, verified
    from modal_round14_common import read, sha
    from modal_round16_scoring import array
    from modal_split_models import mining_models, mining_predict, pca_models, pca_predict
    from PIL import Image

    from inspector.data.transforms import load_image

    assert p["contract"]["phase"] == "test_public"
    os.chdir("/workspace")
    baseline.data.reload()
    lane, bundles = p["contract"]["lane"], p["bundles"]
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    if lane == "classic":
        models = classic_models(bundles["classic"], cat)
        root, index = category_index(bundles["classic"], cat)
        fields = {"base": (root, index)}
    elif lane == "pca":
        models = pca_models(bundles, cat, p["sources"])
        root, index = category_index(bundles["pca"], cat)
        fields = {"pca": (root, index)}
    else:
        assert lane == "mining"
        models = mining_models(bundles, cat, p["sources"])
        root, index = category_index(bundles["hm"], cat)
        fields = {"hm": (root, index)}
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    records = index["records"]["test_public"]
    assert len(records) == p["contract"]["images"][cat]
    assert all(Path(r["id"]).parts[1] == "test_public" for r in records)
    lookup = {f: {r["id"]: r for r in doc["records"]["test_public"]} for f, (_, doc) in fields.items()}
    expected = {r["path"]: r for r in p["files"][cat]}
    rows, timings = [], []
    worst_errors = dict.fromkeys(fields, 0.)
    maximum_rss = 0.
    for i, row in enumerate(records):
        identity, native = row["id"], row["native"]
        entry = expected[identity]
        key = fingerprint({"model": p["model_identity"], "id": identity, "input_sha256": entry["sha256"]})
        suffix = fingerprint(identity)[:24]
        rel = cat + "/test_public/" + suffix + ".npz"
        path, marker = Path(directory) / rel, Path(directory) / cat / "image-checkpoints" / (suffix + ".json")
        tick = time.perf_counter()
        if marker.exists():
            saved = read(marker)
            assert saved["validated"] and saved["key"] == key and saved["id"] == identity
            assert verified(path, key) and sha(path) == saved["sha256"]
            if lane == "classic":
                assert sha(Path(directory) / saved["binary"]["path"]) == saved["binary"]["sha256"]
        else:
            source = Path(p["data_root"]) / identity
            assert sha(source) == entry["sha256"]
            image = load_image(source)
            assert [image.shape[1], image.shape[0]] == native
            if lane == "classic":
                value, mask = classic_predict(*models, image)
                actual = {"base": value}
                binary = lookup["base"][identity]["binary"]
                assert sha(root / binary["path"]) == binary["sha256"]
                with Image.open(root / binary["path"]) as original:
                    assert np.array_equal(mask, np.asarray(original) > 0), identity + ": strong-mask pixels differ"
            else:
                actual = (pca_predict if lane == "pca" else mining_predict)(models, image)
            errors = {f: relative_rms(a, array(fields[f][0], lookup[f][identity], f)) for f, a in actual.items()}
            assert all(v <= p["contract"]["maximum_relative_rms"][f] for f, v in errors.items()), identity + ": " + str(errors)
            save_npz(path, actual, key)
            saved = {**{k: row[k] for k in ("id", "native", "label")}, "path": rel, "key": key,
                     "sha256": sha(path), "input_sha256": entry["sha256"], "relative_rms": errors, "validated": True}
            if lane == "classic":
                rel_mask = cat + "/masks/" + suffix + ".png"
                target = Path(directory) / rel_mask
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(target)
                with Image.open(target) as restored:
                    assert np.array_equal(np.asarray(restored) > 0, mask)
                saved["binary"] = {"path": rel_mask, "sha256": sha(target)}
            baseline.write_json(marker, saved)
        for field, error in saved["relative_rms"].items():
            worst_errors[field] = max(worst_errors[field], error)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - tick)
        maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss / 2**30)
        rows.append(saved)
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}: restored {lane} shadow {i + 1}/{len(records)}", flush=True)
    result = {"passed": True, "records": rows, "images": len(rows), "load_seconds": load_seconds,
              "query_seconds": timings, "maximum_relative_rms": worst_errors,
              "strong_masks_pixel_equal": lane == "classic", "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
              "maximum_observed_rss_gib": maximum_rss, "optimizer_steps": 0, "private_rgb_opened": 0,
              "model_identity": p["model_identity"]}
    baseline.write_json(Path(directory) / cat / "query.json", result)
    baseline.results.commit()
    return {"passed": True, "images": len(rows), "maximum_relative_rms": worst_errors,
            "query_metadata_sha256": sha(Path(directory) / cat / "query.json")}
