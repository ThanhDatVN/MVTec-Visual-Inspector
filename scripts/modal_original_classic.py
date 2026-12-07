"""Separate original M02 legacy and R20 native arithmetic processes and query passes."""
from __future__ import annotations

import os
from pathlib import Path

from modal_full_models import category_index
from modal_head_common import fingerprint, save_npz, verified
from modal_round14_common import read, sha


def configured_model(bundle, cat, name):
    import numpy as np
    import torch
    from modal_bank_checkpoint import restore_fitted_bank

    from inspector.config import deep_merge, load_config
    from inspector.data.transforms import ImageTransform
    from inspector.models import build_model
    from inspector.models.patchcore import PatchCore
    from inspector.runner import model_kwargs, transform_from_config
    from inspector.utils.seed import seed_everything

    root, index = category_index(bundle, cat)
    seed_everything(0)
    torch.set_num_threads(4)
    if name == "native_cnn":
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = PatchCore(transform=ImageTransform(mode="none", long_side=None), backbone="wide_resnet50_2",
                          weights="IMAGENET1K_V1", layers=("layer2",), projection_dim=512,
                          bank_ratio=None, bank_size=10000, patch_pool=3, reweight=False,
                          query_chunk=1024, batch_size=1, feature_dtype="float16", device="cuda", seed=0)
    else:
        assert not os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        torch.use_deterministic_algorithms(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        method, recipe = ("tiled_knn", "candidate-v5-component-dinov3hplus.yaml") if name == "dino" else ("patchcore", "candidate-v3-patchcore-1280.yaml")
        cfg = deep_merge(load_config("/workspace/configs/data/mvtec_ad2.yaml"), load_config("/workspace/configs/recipes/" + recipe))
        model = build_model(method, transform_from_config(cfg), seed=0, device="cuda", **model_kwargs(cfg, method))
    bank = root / cat / "banks" / name
    if name == "dino":
        meta = read(bank / "meta.json")
        restore_fitted_bank(model, bank, expected_provenance=meta["provenance"])
    elif name == "native_cnn":
        meta = read(bank / "bank-metadata.json")
        assert sha(bank / "bank.npz") == meta["bank_sha256"] and verified(bank / "bank.npz", meta["key"])
        with np.load(bank / "bank.npz", allow_pickle=False) as z:
            model.memory_bank = z["bank"].copy()
        model._bank_tensor, model._fitted = None, True
    else:
        meta = read(bank / "bank-metadata.json")
        assert sha(bank / "bank.npz") == meta["sha256"] and verified(bank / "bank.npz", meta["key"])
        with np.load(bank / "bank.npz", allow_pickle=False) as z:
            state = {k: z[k].copy() for k in ("memory_bank", "bank_sources", "grid")}
        state.update({k: meta[k] for k in ("hparams", "transform", "stats")})
        model.load_state_dict(state)
    return model, index


def normalized(model, name, index, image):
    import cv2
    import numpy as np
    from ad2_e21_fusion import quarter

    from inspector.models.base import postprocess_map

    prediction = model.predict_raw(image)
    raw = prediction.raw_map.astype(np.float16).astype(np.float32)
    sigma = 0 if name == "native_cnn" else index["smoothing_sigma"]["tiled_knn" if name == "dino" else "patchcore"]
    value = postprocess_map(raw, input_size=prediction.input_size, native_size=prediction.native_size, sigma=sigma)
    if name == "native_cnn":
        value = cv2.GaussianBlur(value.astype(np.float32), (0, 0), 4.)
    scale = index[{"dino": "dino_p95", "native_cnn": "native_cnn_p95", "mask_cnn": "legacy_cnn_p95"}[name]]
    value = quarter(value) / scale
    assert value.dtype == np.float32 and np.isfinite(value).all()
    return value


def run(cat, p, directory, records, *, phase, repeat=False):
    import gc
    import time

    import cv2
    import modal_baseline as baseline
    import numpy as np
    import psutil
    import torch
    from PIL import Image

    from inspector.data.transforms import load_image
    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import MaskRule

    assert phase in ("validation", "test_public", "test_private", "test_private_mixed")
    if phase.startswith("test_private"):
        assert p.get("private_permit", {}).get("passed") is True
    assert all(Path(r["id"]).parts[:2] == (cat, phase) for r in records)
    assert phase != "validation" or all(r["label"] == 0 for r in records)
    lane = p["contract"]["lane"]
    assert lane in ("legacy", "native")
    baseline.data.reload()
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    root, index = category_index(p["bundles"]["classic"], cat)
    inputs = {r["path"]: r for r in p["files"][cat]}
    field = "dino" if lane == "legacy" else "native_cnn"
    names = ("dino", "mask_cnn") if lane == "legacy" else ("native_cnn",)
    repeats = [*records, records[0]] if repeat else records
    rows = {}
    timings = np.zeros(len(repeats), np.float64)
    total_load, maximum_rss, reused = 0., 0., 0
    for name in names:
        tick = time.perf_counter()
        model, _ = configured_model(p["bundles"]["classic"], cat, name)
        torch.cuda.synchronize()
        total_load += time.perf_counter() - tick
        for i, row in enumerate(repeats):
            identity, native = row["id"], tuple(row["native"])
            key = fingerprint({"model": p["model_identity"], "field": field, "id": identity, "input_sha256": inputs[identity]["sha256"]})
            suffix = fingerprint(identity)[:24]
            rel = f"{cat}/{phase}/{suffix}.npz"
            path = Path(directory) / rel
            record_file = Path(directory) / cat / "image-checkpoints" / (suffix + ".json")
            tick = time.perf_counter()
            rgb = Path(p["data_root"]) / identity
            assert sha(rgb) == inputs[identity]["sha256"]
            image = load_image(rgb)
            assert (image.shape[1], image.shape[0]) == native
            is_repeat = repeat and i == len(records)
            cached_mask = None
            if not repeat and name == "mask_cnn" and record_file.is_file():
                saved = read(record_file)
                if saved["key"] == key and saved["sha256"] == sha(path) and saved.get("binary"):
                    binary_path = Path(directory) / saved["binary"]["path"]
                    assert sha(binary_path) == saved["binary"]["sha256"]
                    with Image.open(binary_path) as prior:
                        cached_mask = np.asarray(prior) > 0
            if not repeat and name != "mask_cnn" and verified(path, key):
                with np.load(path, allow_pickle=False) as z:
                    value = z[field].copy()
                assert value.dtype == np.float32 and np.isfinite(value).all()
                reused += 1
            elif cached_mask is None:
                value = normalized(model, name, index, image)
            if name != "mask_cnn":
                if is_repeat:
                    assert verified(path, key)
                    with np.load(path, allow_pickle=False) as z:
                        assert np.array_equal(z[field], value)
                else:
                    if repeat or not verified(path, key):
                        save_npz(path, {field: value}, key)
                    rows[identity] = {"id": identity, "native": list(native), "label": row.get("label"), "path": rel, "key": key,
                                      "sha256": sha(path), "input_sha256": inputs[identity]["sha256"]}
                    if not repeat and lane == "legacy" and record_file.is_file():
                        prior = read(record_file)
                        if prior["key"] == key and prior["sha256"] == rows[identity]["sha256"] and prior.get("binary"):
                            assert sha(Path(directory) / prior["binary"]["path"]) == prior["binary"]["sha256"]
                            rows[identity]["binary"] = prior["binary"]
            else:
                assert verified(path, key)
                if cached_mask is None:
                    with np.load(path, allow_pickle=False) as z:
                        combined = np.maximum(z["dino"], value)
                    native_map = postprocess_map(combined, input_size=native, native_size=native, sigma=0.)
                    policy = index["mask_policy"]
                    mask = MaskRule(**policy["rule"]).apply(native_map, policy["threshold"])
                else:
                    mask = cached_mask
                    assert mask.shape == image.shape[:2]
                    reused += 1
                rel_mask = f"{cat}/masks/{suffix}.png"
                destination = Path(directory) / rel_mask
                if is_repeat:
                    with Image.open(destination) as prior:
                        assert np.array_equal(np.asarray(prior) > 0, mask)
                else:
                    if phase == "test_public":
                        expected = row["binary"]
                        assert sha(root / expected["path"]) == expected["sha256"]
                        with Image.open(root / expected["path"]) as original:
                            assert np.array_equal(np.asarray(original) > 0, mask), identity + ": legacy mask differs"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(destination)
                    with Image.open(destination) as restored:
                        assert np.array_equal(np.asarray(restored) > 0, mask)
                    rows[identity]["binary"] = {"path": rel_mask, "sha256": sha(destination)}
            if not is_repeat:
                baseline.write_json(record_file, rows[identity])
            torch.cuda.synchronize()
            timings[i] += time.perf_counter() - tick
            maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss / 2**30)
            if i % 16 == 15:
                baseline.results.commit()
            if i % 40 == 0:
                print(f"{cat}/{phase}: original {name} {i + 1}/{len(repeats)}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        baseline.results.commit()
    return {"passed": True, "operational_only": True, "records": list(rows.values()), "images": len(rows),
            "load_seconds": total_load, "query_seconds": timings.tolist(), "maximum_observed_rss_gib": maximum_rss,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30, "warm_repeat_bit_equal": repeat,
            "backend": {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32},
            "private_rgb_opened": len(rows) if phase.startswith("test_private") else 0,
            "public_gt_opened": 0, "optimizer_steps": 0, "reused_component_images": reused,
            "model_identity": p["model_identity"]}
