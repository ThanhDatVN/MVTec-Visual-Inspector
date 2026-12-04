"""Shared forward inference; frozen cosine replay and two normal residual scorers."""
from __future__ import annotations

from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round11_common import frozen_folder, read


def load_network(cat, payload):
    import numpy as np
    import torch
    from modal_context_reconstruction import native_groups, networks
    from modal_dinov3_7b_maps import setup
    from modal_round4_features import backend_identity

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    folder, fit = frozen_folder(cat, payload)
    teacher = setup(payload).requires_grad_(False)
    backend = backend_identity()
    assert backend == fit["backend"]
    net = networks(payload["frozen_r33"]["config"]["decoder"])["pointwise"]
    with np.load(folder / "weights.npz", allow_pickle=False) as z:
        net.load_state_dict({k: torch.as_tensor(z["pointwise/" + k].copy()) for k in net.state_dict()}, strict=True)
    net.cuda().eval().requires_grad_(False)
    root = Path(payload["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}

    def infer(identity):
        entry = entries[identity]
        path = root / identity
        assert hash_file(path) == entry["sha256"]
        groups, grid, native, padded, _ = native_groups(teacher, load_image(path),
            payload["frozen_r33"]["config"]["teacher_layers"], anchor=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictions = net(groups)
        return groups, predictions, grid, native, padded

    return infer, backend, fit, folder, teacher, net


def torch_scores(groups, predictions, fitted):
    import torch
    from modal_context_reconstruction import token_scores

    with torch.autocast("cuda", enabled=False):
        l2, z = [], []
        for i, (f, p) in enumerate(zip(groups, predictions)):
            r = f.float() - fitted["alpha"][i] * p.float()
            l2.append(r.square().mean(dim=-1))
            z.append(((r - fitted["mu"][i]) ** 2 / fitted["denominator"][i]).mean(dim=-1))
        return {"cosine": token_scores(groups, predictions), "aligned_l2": sum(l2) / 2, "residual_z": sum(z) / 2}


def to_device(fitted):
    import torch

    return {n: torch.as_tensor(fitted[n], dtype=torch.float32, device="cuda") for n in ("alpha", "mu", "denominator")}


def gpu_fixture():
    import numpy as np
    import torch
    from modal_residual_statistics import fit_statistics, numpy_scores

    rng = np.random.default_rng(141)
    p = rng.normal(size=(2, 31, 7)).astype(np.float32)
    f = (2 * p + rng.normal(size=p.shape)).astype(np.float32)
    fd, pd = f.astype(np.float64), p.astype(np.float64)
    sums = {"f": fd.sum(axis=1), "p": pd.sum(axis=1), "ff": (fd * fd).sum(axis=1),
            "pp": (pd * pd).sum(axis=1), "fp": (fd * pd).sum(axis=1)}
    fitted = fit_statistics(sums, 31, .1)
    expected = numpy_scores(f, p, fitted)
    actual = torch_scores([torch.as_tensor(a[None], device="cuda") for a in f],
                          [torch.as_tensor(a[None], device="cuda") for a in p], to_device(fitted))
    errors = {n: float(np.linalg.norm(actual[n][0].cpu().numpy() - a) / np.linalg.norm(a)) for n, a in expected.items()}
    assert max(errors.values()) < 3e-6
    return errors


def map_scores(inference, fitted):
    from modal_round7_nn import nn_map

    groups, predictions, grid, native, padded = inference
    scores = torch_scores(groups, predictions, fitted)
    return {n: nn_map(v[0].cpu().numpy(), grid, padded, native) for n, v in scores.items()}, native


def fit_normal(cat, payload, directory):
    import numpy as np
    import torch
    from modal_local_subspaces import replay_error
    from modal_residual_statistics import fit_statistics
    from modal_round7_nn import calibration

    from inspector.utils.hashing import hash_file

    infer, backend, source_fit, parent, teacher, net = load_network(cat, payload)
    fixture = gpu_fixture()
    torch.cuda.reset_peak_memory_stats()
    sums = {n: torch.zeros((2, 4096), device="cuda", dtype=torch.float64) for n in ("f", "p", "ff", "pp", "fp")}
    count, fit_records = 0, []
    for i, identity in enumerate(payload["roles"][cat]["fit"]):
        groups, predictions, grid, _, _ = infer(identity)
        for g, (f, p) in enumerate(zip(groups, predictions)):
            f, p = f[0].double(), p[0].double()
            sums["f"][g] += f.sum(dim=0)
            sums["p"][g] += p.sum(dim=0)
            sums["ff"][g] += f.square().sum(dim=0)
            sums["pp"][g] += p.square().sum(dim=0)
            sums["fp"][g] += (f * p).sum(dim=0)
        count += groups[0].shape[1]
        fit_records.append({"id": identity, "grid": list(grid), "tokens": groups[0].shape[1]})
        del groups, predictions, f, p
        if i % 16 == 0:
            print(f"{cat}: frozen normal residual statistics {i + 1}/48", flush=True)
    fitted = fit_statistics({n: a.cpu().numpy() for n, a in sums.items()}, count, payload["contract"]["shrinkage"])
    del sums
    folder = Path(directory) / cat
    path = folder / "residual-statistics.npz"
    fit_key = fingerprint({"policy": payload["identity"], "weights": source_fit["sha256"], "fit_ids": payload["roles"][cat]["fit"]})
    save_npz(path, fitted, fit_key)
    with np.load(path, allow_pickle=False) as z:
        assert all(np.array_equal(z[n], v) for n, v in fitted.items())
    device = to_device(fitted)
    heldout = {}
    for role in ("selection", "audit"):
        means = {n: [] for n in ("aligned_l2", "residual_z")}
        for identity in payload["roles"][cat][role]:
            groups, predictions, _, _, _ = infer(identity)
            scores = torch_scores(groups, predictions, device)
            for n in means:
                means[n].append(float(scores[n].mean()))
            del groups, predictions, scores
        ratios = {n: float(np.mean(v) / fitted["fit_l2_mean" if n == "aligned_l2" else "fit_z_mean"]) for n, v in means.items()}
        heldout[role] = {"mean_scores": {n: float(np.mean(v)) for n, v in means.items()}, "fit_ratios": ratios,
                         "ids": payload["roles"][cat][role]}
    previous = read(parent / "normal.json")
    old_rows = {r["id"]: r for r in previous["records"]}
    records, maps_by_arm, replay = [], {n: [] for n in payload["contract"]["arms"]}, []
    for identity in payload["normal_order"][cat]:
        assert identity in old_rows and not old_rows[identity]["label"]
        maps, native = map_scores(infer(identity), device)
        old = old_rows[identity]
        source = Path("/results" + payload["frozen_r33"]["directory"]) / old["path"]
        assert hash_file(source) == old["sha256"] and verified(source, old["key"])
        with np.load(source, allow_pickle=False) as z:
            error = replay_error(maps["cosine"], z["pointwise"])
        replay.append({"id": identity, "cosine_relative_rms": error})
        target = folder / "validation" / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"policy": payload["identity"], "id": identity, "statistics": hash_file(path)})
        save_npz(target, maps, key)
        records.append({"id": identity, "native": list(native), "label": 0, "mask": None,
                        "path": target.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(target)})
        for n, a in maps.items():
            maps_by_arm[n].append(a)
    p95 = {n: calibration(a, records) for n, a in maps_by_arm.items()}
    p95_error = abs(p95["cosine"] / previous["p95"]["pointwise"] - 1)
    peak = torch.cuda.max_memory_allocated() / 2**30
    gate = payload["contract"]["normal_gate"]
    held_max = max(v for r in heldout.values() for v in r["fit_ratios"].values())
    passed = (held_max <= gate["maximum_heldout_fit_mean_score_ratio"] and
              max(r["cosine_relative_rms"] for r in replay) <= gate["normal_cosine_relative_rms_max"] and
              p95_error <= gate["cosine_p95_relative_error_max"] and peak <= gate["maximum_vram_gib"] and
              all(np.isfinite(v) and v > 0 for v in p95.values()))
    assert not any(p.grad is not None for p in teacher.parameters()) and not any(p.requires_grad for p in net.parameters())
    result = {"passed": bool(passed), "records": records, "p95": p95, "backend": backend, "weights_sha256": source_fit["sha256"],
              "fit_ids": payload["roles"][cat]["fit"], "fit_records": fit_records, "fit_tokens": count,
              "statistics": {"path": path.relative_to(Path(directory)).as_posix(), "key": fit_key, "sha256": hash_file(path),
                             "alpha": fitted["alpha"].tolist(), "fit_l2_mean": float(fitted["fit_l2_mean"]), "fit_z_mean": float(fitted["fit_z_mean"]),
                             "variance_min_max": [[float(a.min()), float(a.max())] for a in fitted["variance"]],
                             "negative_variance_entries_before_clamp": int(fitted["negative_variance_entries_before_clamp"])},
              "heldout": heldout, "normal_cosine_replay": replay, "cosine_p95_relative_error": p95_error,
              "gpu_numpy_fixture_relative_errors": fixture, "peak_vram_gib": peak, "optimizer_steps": 0,
              "public_rgb_opened": 0, "numerical_teacher_supplier": "Unchanged native_groups full-backbone anchor=True; no early-stop/cache activation"}
    baseline.write_json(folder / "normal.json", result)
    baseline.results.commit()
    return {"passed": bool(passed)}


def public(cat, payload, directory):
    import numpy as np
    import torch
    from modal_local_subspaces import replay_error

    from inspector.utils.hashing import hash_file

    for c in payload["contract"]["categories"]:
        assert read(Path(directory) / c / "normal.json")["passed"]
    infer, backend, fit, _, _, _ = load_network(cat, payload)
    normal = read(Path(directory) / cat / "normal.json")
    assert backend == normal["backend"] and fit["sha256"] == normal["weights_sha256"]
    info = normal["statistics"]
    path = Path(directory) / info["path"]
    assert hash_file(path) == info["sha256"] and verified(path, info["key"])
    with np.load(path, allow_pickle=False) as z:
        fitted = {n: z[n].copy() for n in ("alpha", "mu", "denominator")}
    device = to_device(fitted)
    replay = []
    for row in normal["records"][:2]:
        maps, _ = map_scores(infer(row["id"]), device)
        path = Path(directory) / row["path"]
        assert hash_file(path) == row["sha256"] and verified(path, row["key"])
        with np.load(path, allow_pickle=False) as z:
            errors = {n: replay_error(a, z[n]) for n, a in maps.items()}
        assert max(errors.values()) <= 1e-5
        replay.append({"id": row["id"], "relative_rms": errors})
    parent, _ = frozen_folder(cat, payload)
    old_rows = {r["id"]: r for r in read(parent / "inference.json")["records"]}
    records = []
    torch.cuda.reset_peak_memory_stats()
    for i, identity in enumerate(payload["public_order"][cat]):
        maps, native = map_scores(infer(identity), device)
        maps = {n: (a / normal["p95"][n]).astype(np.float32) for n, a in maps.items()}
        path = Path(directory) / cat / "test_public" / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"policy": payload["identity"], "id": identity, "statistics": info["sha256"]})
        save_npz(path, maps, key)
        row = old_rows[identity]
        assert row["native"] == list(native)
        records.append({**row, "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(path)})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}: shared frozen-decoder public scores {i + 1}/{len(old_rows)}", flush=True)
    result = {"records": records, "backend": backend, "weights_sha256": fit["sha256"], "frozen_normal_replay": replay,
              "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30, "optimizer_steps": 0}
    baseline.write_json(Path(directory) / cat / "inference.json", result)
    baseline.results.commit()
    return {"passed": True}
