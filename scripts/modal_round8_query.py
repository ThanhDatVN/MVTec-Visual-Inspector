"""Frozen grouped decoder calibration/public inference and exact PCA quality anchor."""

from __future__ import annotations

import json
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round7_common import pca_fit
from modal_round7_nn import calibration, nn_map, pca_maps


def compute(cat, split, payload, directory):
    import cv2
    import numpy as np
    import torch
    from modal_context_reconstruction import native_groups, networks, token_scores
    from modal_dinov3_7b_maps import setup
    from modal_local_subspaces import replay_error
    from modal_round4_features import backend_identity

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    baseline.data.reload()
    cfg = payload["contract"]
    teacher = setup(payload).requires_grad_(False)
    backend = backend_identity()
    folder = Path(directory) / cat
    fit = json.loads((folder / "fit-receipt.json").read_text())
    key = fingerprint({"payload": payload["identity"], "cat": cat, "roles": payload["roles"][cat]})
    weights = folder / "weights.npz"
    if not fit["passed"] or fit["backend"] != backend or hash_file(weights) != fit["sha256"] or not verified(weights, key):
        raise ValueError("decoder fit/weights/backend changed")
    nets = networks(cfg["decoder"])
    with np.load(weights, allow_pickle=False) as z:
        for n, net in nets.items():
            net.load_state_dict({k: torch.as_tensor(z[n + "/" + k].copy()) for k in net.state_dict()})
            net.cuda().eval().requires_grad_(False)
    fitted, anchor = pca_fit(cat, payload, backend)
    root = Path(payload["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}
    samples = {s.rel_id(root): s for s in discover_split(root, cat, split, layout="mvtec_ad2")}
    order = payload["normal_order" if split == "validation" else "public_order"][cat]
    if set(samples) != set(order):
        raise ValueError("query identity mismatch")

    def image_maps(identity):
        path = root / identity
        if hash_file(path) != entries[identity]["sha256"]:
            raise ValueError("query RGB changed")
        groups, grid, native, padded, raw = native_groups(teacher, load_image(path), cfg["teacher_layers"], anchor=True)
        pc = pca_maps(raw, fitted, grid, native, padded)
        maps = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for n, net in nets.items():
                values = token_scores(groups, net(groups))[0].cpu().numpy()
                maps[n] = nn_map(values, grid, padded, native)
        pca = ((pc[0] / anchor["p95"]["layers"][0] + pc[1] / anchor["p95"]["layers"][1])
               / 2 / anchor["p95"]["aggregate"]).astype(np.float32)
        return maps, pca, pc, native

    replay = []
    if split != "validation":
        for c in cfg["categories"]:
            if not json.loads((Path(directory) / c / "normal.json").read_text())["passed"]:
                raise ValueError("both category calibration gates required before public")
        normal = json.loads((folder / "normal.json").read_text())
        for row in normal["records"][:2]:
            maps, pca, _, _ = image_maps(row["id"])
            path = Path(directory) / row["path"]
            if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
                raise ValueError("normal replay artifact changed")
            with np.load(path, allow_pickle=False) as z:
                errors = {n: replay_error(m, z[n]) for n, m in {**maps, "pca": pca}.items()}
            if max(errors.values()) > 1e-5:
                raise ValueError("frozen decoder map replay failed")
            replay.append({"id": row["id"], "relative_rms": errors})
    torch.cuda.reset_peak_memory_stats()
    records, normal_maps, pca_layers = [], {n: [] for n in nets}, [[], []]
    for i, identity in enumerate(order):
        sample = samples[identity]
        if entries[identity]["split"] != split or (split == "validation" and sample.label):
            raise ValueError("query split/normal label mismatch")
        maps, pca, pc, native = image_maps(identity)
        if split == "validation":
            for n in nets:
                normal_maps[n].append(maps[n])
            for li in range(2):
                pca_layers[li].append(pc[li])
        else:
            maps = {n: m / normal["p95"][n] for n, m in maps.items()}
        path = folder / split / (fingerprint(identity)[:24] + ".npz")
        record_key = fingerprint({"payload": payload["identity"], "fit_sha": fit["sha256"], "id": identity, "split": split})
        save_npz(path, {**maps, "pca": pca}, record_key)
        records.append({"id": identity, "native": list(native), "label": int(sample.label),
                        "mask": str(sample.mask_path) if sample.mask_path else None,
                        "path": path.relative_to(Path(directory)).as_posix(), "key": record_key, "sha256": hash_file(path)})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}/{split}: frozen reconstruction {i + 1}/{len(order)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {"status": "completed", "records": records, "backend": backend,
              "weights_sha256": fit["sha256"], "peak_vram_gib": peak}
    if split == "validation":
        scales = [calibration(m, records) for m in pca_layers]
        combined = [(a / anchor["p95"]["layers"][0] + b / anchor["p95"]["layers"][1]) / 2 for a, b in zip(*pca_layers)]
        aggregate = calibration(combined, records)
        errors = [abs(a / b - 1) for a, b in zip([*scales, aggregate], [*anchor["p95"]["layers"], anchor["p95"]["aggregate"]])]
        own = {n: calibration(m, records) for n, m in normal_maps.items()}
        passed = (max(errors) <= cfg["normal_gate"]["pca_normal_p95_relative_error_max"]
                  and peak <= cfg["normal_gate"]["maximum_vram_gib"] and all(np.isfinite(v) and v > 0 for v in own.values()))
        result.update(passed=bool(passed), p95=own, pca_normal_p95_relative_errors=errors,
                      test_images_opened=0, scope="Numerical/calibration gates; no population FPR guarantee")
    else:
        if peak > cfg["normal_gate"]["maximum_vram_gib"]:
            raise ValueError("public memory cap exceeded")
        result.update(frozen_normal_map_replay=replay)
    baseline.write_json(folder / ("normal.json" if split == "validation" else "inference.json"), result)
    baseline.results.commit()
    return {"passed": result.get("passed", True)}


def evaluate(cat, payload, directory):
    import cv2
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    folder = Path(directory) / cat
    inference = json.loads((folder / "inference.json").read_text())
    rows = inference["records"]
    if [r["id"] for r in rows] != payload["public_order"][cat]:
        raise ValueError("metric public order changed")
    acc = {n: accumulators(rows) for n in (*payload["contract"]["arms"], "pca")}
    expected = {r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"}
    for row in rows:
        path = Path(directory) / row["path"]
        if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
            raise ValueError("metric maps changed")
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != set(acc):
                raise ValueError("unexpected reconstruction arm")
            for n in acc:
                add_scores(acc[n], z[n], row, expected)
    metrics = {n: finish(a) for n, a in acc.items()}
    anchor = payload["pca_reference"]["categories"][cat]["expected_pca_aupro_005"]
    if any(abs(metrics["pca"][s] - anchor[s]) > 1e-10 for s in ("all", "regular", "shift")):
        raise ValueError("PCA public quality anchor replay failed")
    result = {"aupro_005": metrics, "public_images": len(rows), "pca_anchor_replay_passed": True,
              "weights_sha256": inference["weights_sha256"], "frozen_normal_map_replay": inference["frozen_normal_map_replay"]}
    baseline.write_json(folder / "evaluation.json", result)
    baseline.results.commit()
    return result
