"""Matched48 full-native PCA fits, explicit smoothing/calibration controls and frozen query."""

from __future__ import annotations

import json
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round7_common import pca_fit
from modal_round7_nn import calibration, nn_map


def raw_maps(groups, late, fitted, anchor, grid, padded, native):
    from modal_local_subspaces import residual_grid, to_quarter

    old = residual_grid(late, anchor, grid).cpu().numpy()[:, 0]
    maps = {
        "old0": [to_quarter(a, padded, native) for a in old],
        "old4": [nn_map(a.reshape(-1), grid, padded, native) for a in old],
    }
    for name, values in (("late48", late), ("group48", [g[0] for g in groups])):
        spaces = [[space] for space in fitted[name]]
        residual = residual_grid(values, spaces, grid).cpu().numpy()[:, 0]
        maps[name] = [nn_map(a.reshape(-1), grid, padded, native) for a in residual]
    return maps


def combine(layers, scales):
    import numpy as np

    return ((layers[0] / scales["layers"][0] + layers[1] / scales["layers"][1])
            / 2 / scales["aggregate"]).astype(np.float32)


def calibrated_maps(maps, normal, old_scales):
    return {
        "anchor64_s0": combine(maps["old0"], old_scales),
        "anchor64_s4_fixed": combine(maps["old4"], old_scales),
        "anchor64_s4_cal": combine(maps["old4"], normal["scales"]["old4"]),
        "late48_s4": combine(maps["late48"], normal["scales"]["late48"]),
        "group48_s4": combine(maps["group48"], normal["scales"]["group48"]),
    }


def compute(cat, split, payload, directory):
    import cv2
    import numpy as np
    import torch
    from modal_context_reconstruction import native_groups
    from modal_dinov3_7b_maps import setup
    from modal_local_subspaces import replay_error
    from modal_round4_features import backend_identity, eig_fit
    from modal_streaming_moments import merge_moments

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    cfg = payload["contract"]
    cv2.setNumThreads(4)
    baseline.data.reload()
    model = setup(payload).requires_grad_(False)
    backend = backend_identity()
    anchor, info = pca_fit(cat, payload, backend)
    folder = Path(directory) / cat
    root = Path(payload["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}
    fit_key = fingerprint({"payload": payload["identity"], "category": cat, "fit_ids": payload["fit_ids"][cat], "backend": backend})
    fit_path = folder / "pca48.npz"
    torch.cuda.reset_peak_memory_stats()

    def extract(identity):
        path = root / identity
        if hash_file(path) != entries[identity]["sha256"]:
            raise ValueError("normal/query RGB changed")
        return native_groups(model, load_image(path), cfg["teacher_layers"], anchor=True)

    if split == "validation":
        moments = {n: [None, None] for n in ("late48", "group48")}
        for i, identity in enumerate(payload["fit_ids"][cat]):
            if entries[identity]["label"] or entries[identity]["split"] != "train":
                raise ValueError("PCA fit must use the fixed normal training originals")
            groups, _, _, _, late = extract(identity)
            for name, values in (("late48", late), ("group48", [g[0] for g in groups])):
                for li, q in enumerate(values):
                    moments[name][li] = merge_moments(moments[name][li], q.double())
            if i % 16 == 0:
                print(f"{cat}: same48 late/group moments {i + 1}/48", flush=True)
        fitted, checks, arrays = {}, {}, {}
        for name, values in moments.items():
            fitted[name], checks[name] = [], []
            for li, moment in enumerate(values):
                mean, basis, eigenvalues, check = eig_fit(moment, cfg["normal_gate"]["pca_numeric_tolerance"])
                fitted[name].append((mean, basis))
                checks[name].append(check)
                arrays.update({f"{name}_mean{li}": mean.cpu().numpy(), f"{name}_basis{li}": basis.cpu().numpy(),
                               f"{name}_values{li}": eigenvalues.cpu().numpy()})
        save_npz(fit_path, arrays, fit_key)
        baseline.write_json(folder / "fit-receipt.json", {"status": "completed", "passed": True,
                            "key": fit_key, "sha256": hash_file(fit_path), "backend": backend,
                            "fit_ids": payload["fit_ids"][cat], "checks": checks, "test_images_opened": 0})
        baseline.results.commit()
        del moments, values, moment, arrays, eigenvalues, groups, late, q
        torch.cuda.empty_cache()
    else:
        for c in cfg["categories"]:
            if not json.loads((Path(directory) / c / "normal.json").read_text())["passed"]:
                raise ValueError("both normal gates required before public")
        normal = json.loads((folder / "normal.json").read_text())
        fit = json.loads((folder / "fit-receipt.json").read_text())
        if fit["backend"] != backend or hash_file(fit_path) != fit["sha256"] or not verified(fit_path, fit_key):
            raise ValueError("matched PCA weights/backend changed")
        with np.load(fit_path, allow_pickle=False) as z:
            fitted = {name: [(torch.as_tensor(z[f"{name}_mean{i}"].copy(), device="cuda"),
                              torch.as_tensor(z[f"{name}_basis{i}"].copy(), device="cuda")) for i in range(2)]
                      for name in ("late48", "group48")}
    samples = {s.rel_id(root): s for s in discover_split(root, cat, split, layout="mvtec_ad2")}
    order = payload["normal_order" if split == "validation" else "public_order"][cat]
    if set(samples) != set(order):
        raise ValueError("PCA query identity mismatch")
    replay = []
    if split != "validation":
        for row in normal["records"][:2]:
            groups, grid, native, padded, late = extract(row["id"])
            maps = calibrated_maps(raw_maps(groups, late, fitted, anchor, grid, padded, native), normal, info["p95"])
            path = Path(directory) / row["path"]
            if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
                raise ValueError("matched normal map changed")
            with np.load(path, allow_pickle=False) as z:
                errors = {n: replay_error(a, z[n]) for n, a in maps.items()}
            replay.append({"id": row["id"], "relative_rms": errors})
    records = []
    normal_layers = {n: [[], []] for n in ("old0", "old4", "late48", "group48")}
    for i, identity in enumerate(order):
        sample = samples[identity]
        if entries[identity]["split"] != split or (split == "validation" and sample.label):
            raise ValueError("PCA query split/label mismatch")
        groups, grid, native, padded, late = extract(identity)
        maps = raw_maps(groups, late, fitted, anchor, grid, padded, native)
        key = fingerprint({"fit": fit_key, "id": identity, "split": split})
        if split == "validation":
            arrays = {name + str(li): a for name, layers in maps.items() for li, a in enumerate(layers)}
            for name, layers in maps.items():
                for li, a in enumerate(layers):
                    normal_layers[name][li].append(a)
            path = folder / split / "layers" / (fingerprint(identity)[:24] + ".npz")
        else:
            arrays = calibrated_maps(maps, normal, info["p95"])
            path = folder / split / (fingerprint(identity)[:24] + ".npz")
        save_npz(path, arrays, key)
        records.append({"id": identity, "native": list(native), "label": int(sample.label),
                        "mask": str(sample.mask_path) if sample.mask_path else None,
                        "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(path)})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}/{split}: fixed layer controls {i + 1}/{len(order)}", flush=True)
        del groups, late, arrays, maps
    result = {"status": "completed", "backend": backend, "records": records,
              "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30}
    if split == "validation":
        def fit_scales(layers):
            scale = [calibration(a, records) for a in layers]
            combined = [(a / scale[0] + b / scale[1]) / 2 for a, b in zip(*layers)]
            return {"layers": scale, "aggregate": calibration(combined, records)}

        anchor_scales = [calibration(a, records) for a in normal_layers["old0"]]
        # Frozen anchor aggregate must use the original layer scales, not newly rounded values.
        anchor_aggregate = calibration([(a / info["p95"]["layers"][0] + b / info["p95"]["layers"][1]) / 2
                                        for a, b in zip(*normal_layers["old0"])], records)
        errors = [abs(a / b - 1) for a, b in zip([*anchor_scales, anchor_aggregate],
                                               [*info["p95"]["layers"], info["p95"]["aggregate"]])]
        scales = {n: fit_scales(normal_layers[n]) for n in ("old4", "late48", "group48")}
        positive = all(np.isfinite(v) and v > 0 for row in scales.values() for v in [*row["layers"], row["aggregate"]])
        final_records = []
        for row in records:
            path = Path(directory) / row["path"]
            if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
                raise ValueError("normal layer maps changed before calibration")
            with np.load(path, allow_pickle=False) as z:
                maps = {n: [z[n + str(li)].copy() for li in range(2)] for n in normal_layers}
            arrays = calibrated_maps(maps, {"scales": scales}, info["p95"])
            target = folder / "validation" / (fingerprint(row["id"])[:24] + ".npz")
            key = fingerprint({"layer_key": row["key"], "calibration": scales})
            save_npz(target, arrays, key)
            final_records.append({**row, "path": target.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(target)})
        result.update(records=final_records, scales=scales, anchor_scale_relative_errors=errors,
                      passed=bool(positive and max(errors) <= cfg["normal_gate"]["anchor_scale_relative_error_max"] and
                                  result["peak_vram_gib"] <= cfg["normal_gate"]["maximum_vram_gib"]), test_images_opened=0)
    else:
        if result["peak_vram_gib"] > cfg["normal_gate"]["maximum_vram_gib"]:
            raise ValueError("PCA memory gate exceeded")
        result["frozen_normal_map_replay"] = replay
    baseline.write_json(folder / ("normal.json" if split == "validation" else "inference.json"), result)
    baseline.results.commit()
    return {"passed": result.get("passed", True)}
