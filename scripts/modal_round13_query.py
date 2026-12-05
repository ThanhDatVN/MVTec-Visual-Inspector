"""Frozen factorial checkpoint calibration and shared public teacher inference."""
from __future__ import annotations

from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round13_common import read


def load_models(cat, payload):
    import numpy as np
    import torch
    from modal_context_reconstruction import native_groups
    from modal_round13_cache import load_teacher
    from modal_routing_gradient import networks

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    teacher, backend = load_teacher(cat, payload)
    info = payload["trained_parent"]
    folder = Path("/results" + info["directory"])
    path = folder / cat / "fit-receipt.json"
    assert hash_file(path) == info["fit_receipt_sha256"][cat]
    fit = read(path)
    key = fingerprint({"policy": info["identity"], "cat": cat, "roles": payload["roles"][cat]})
    weights = folder / cat / "weights.npz"
    assert fit["passed"] and fit["backend"] == backend and fit["key"] == key
    assert hash_file(weights) == fit["sha256"] and verified(weights, key)
    nets = networks(payload["decoder"])
    with np.load(weights, allow_pickle=False) as z:
        for name, net in nets.items():
            net.load_state_dict({k: torch.as_tensor(z[name + "/" + k].copy()) for k in net.state_dict()}, strict=True)
            net.cuda().eval().requires_grad_(False)
    root = Path(payload["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}

    def infer(identity):
        from modal_context_reconstruction import token_scores
        from modal_round7_nn import nn_map

        path = root / identity
        assert hash_file(path) == entries[identity]["sha256"]
        groups, grid, native, padded, _ = native_groups(teacher, load_image(path), payload["frozen_r33"]["config"]["teacher_layers"])
        output = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, net in nets.items():
                scores = token_scores(groups, net(groups))[0].cpu().numpy()
                output[name] = nn_map(scores, grid, padded, native)
        return output, native

    return infer, fit, backend


def compute(cat, split, payload, directory):
    import numpy as np
    import torch
    from modal_local_subspaces import replay_error
    from modal_round7_nn import calibration
    from modal_round11_common import frozen_folder

    from inspector.utils.hashing import hash_file

    infer, fit, backend = load_models(cat, payload)
    folder = Path(directory) / cat
    normal = None
    replay = []
    if split != "validation":
        assert all(read(Path(directory) / c / "normal.json")["passed"] for c in payload["contract"]["categories"])
        normal = read(folder / "normal.json")
        assert normal["weights_sha256"] == fit["sha256"] and normal["backend"] == backend
        for row in normal["records"][:2]:
            maps, _ = infer(row["id"])
            path = Path(directory) / row["path"]
            assert hash_file(path) == row["sha256"] and verified(path, row["key"])
            with np.load(path, allow_pickle=False) as z:
                errors = {n: replay_error(a, z[n]) for n, a in maps.items()}
            assert max(errors.values()) <= 1e-5
            replay.append({"id": row["id"], "relative_rms": errors})
    parent, _ = frozen_folder(cat, payload)
    previous = read(parent / ("normal.json" if split == "validation" else "inference.json"))
    old_rows = {r["id"]: r for r in previous["records"]}
    order = payload["normal_order" if split == "validation" else "public_order"][cat]
    by_arm = {n: [] for n in payload["design"]["arms"]}
    records, historical_errors = [], []
    torch.cuda.reset_peak_memory_stats()
    for i, identity in enumerate(order):
        old = old_rows[identity]
        raw, native = infer(identity)
        assert list(native) == old["native"]
        if split == "validation":
            assert not old["label"]
            for name, value in raw.items():
                by_arm[name].append(value)
            source = Path("/results" + payload["frozen_r33"]["directory"]) / old["path"]
            assert hash_file(source) == old["sha256"] and verified(source, old["key"])
            with np.load(source, allow_pickle=False) as z:
                a, b = raw["mean_std"].astype(np.float64), z["pointwise"].astype(np.float64)
                error = float(np.sqrt(np.mean((a - b) ** 2) / max(1e-12, np.mean(b ** 2))))
            historical_errors.append({"id": identity, "relative_rms": error})
        else:
            raw = {n: (value / normal["p95"][n]).astype(np.float32) for n, value in raw.items()}
        path = folder / split / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"policy": payload["identity"], "weights": fit["sha256"], "id": identity, "split": split})
        save_npz(path, raw, key)
        records.append({**old, "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(path)})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}/{split}: frozen four-head cosine {i + 1}/{len(order)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {"records": records, "backend": backend, "weights_sha256": fit["sha256"], "peak_vram_gib": peak,
              "optimizer_steps": 0, "frozen_normal_replay": replay}
    if split == "validation":
        p95 = {n: calibration(a, records) for n, a in by_arm.items()}
        historical_p95_error = abs(p95["mean_std"] / previous["p95"]["pointwise"] - 1)
        if fit["historical_pointwise_selected_state_max_abs_difference"] == 0:
            assert max(r["relative_rms"] for r in historical_errors) <= 1e-5 and historical_p95_error <= 1e-6
        result.update(passed=bool(peak <= 60 and all(np.isfinite(v) and v > 0 for v in p95.values())), p95=p95,
                      historical_control_normal_errors=historical_errors, historical_control_p95_relative_error=historical_p95_error,
                      historical_control_state_max_abs_difference=fit["historical_pointwise_selected_state_max_abs_difference"],
                      scope="Historical agreement measured; fresh paired mean_std is not silently assumed to be the old selected checkpoint")
    baseline.write_json(folder / ("normal.json" if split == "validation" else "inference.json"), result)
    baseline.results.commit()
    return {"passed": result.get("passed", True)}
