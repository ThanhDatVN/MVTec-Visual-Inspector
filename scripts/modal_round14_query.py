"""Shared native teacher inference with frozen seed0 and four new paired heads."""
from __future__ import annotations

from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round14_common import read, sha


def load_models(cat, p):
    import numpy as np
    import torch
    from modal_round13_cache import load_teacher
    from modal_routing_gradient import networks

    teacher, backend = load_teacher(cat, p)
    info = p["trained_parent"]
    folder = Path("/results" + info["directory"])
    assert sha(folder / cat / "fit-receipt.json") == info["fit_receipt_sha256"][cat]
    fit = read(folder / cat / "fit-receipt.json")
    key = fingerprint({"policy": info["identity"], "cat": cat, "roles": p["roles"][cat], "seeds": p["design"]["seeds"]})
    assert fit["passed"] and fit["backend"] == backend and fit["key"] == key
    weights = folder / cat / "weights.npz"
    assert sha(weights) == fit["sha256"] and verified(weights, key)
    nets = {}
    with np.load(weights, allow_pickle=False) as z:
        for name in p["design"]["arms"]:
            net = networks(p["decoder"])["mean_std"]
            net.load_state_dict({k: torch.as_tensor(z[name + "/" + k].copy()) for k in net.state_dict()}, strict=True)
            nets[name] = net.cuda().eval().requires_grad_(False)
    refroot = Path("/results" + p["assets"]["remote_directory"])
    assert sha(refroot / "reference.json") == p["assets"]["reference_sha256"]
    ref = read(refroot / "reference.json")["categories"][cat]
    old_fit = ref["fit_receipt"]
    path = refroot / "weights" / cat / "weights.npz"
    assert sha(path) == old_fit["sha256"] and verified(path, old_fit["key"])
    with np.load(path, allow_pickle=False) as z:
        for name in ("mean_std", "mean_hm"):
            net = networks(p["decoder"])["mean_std"]
            net.load_state_dict({k: torch.as_tensor(z[name + "/" + k].copy()) for k in net.state_dict()}, strict=True)
            nets[name + "_s0"] = net.cuda().eval().requires_grad_(False)
    assert old_fit["backend"] == backend
    return teacher, nets, fit, ref, backend


def compute(cat, split, p, directory):
    import numpy as np
    import torch
    from modal_context_reconstruction import native_groups, token_scores
    from modal_local_subspaces import replay_error
    from modal_round7_nn import calibration, nn_map

    from inspector.data.transforms import load_image

    teacher, nets, fit, ref, backend = load_models(cat, p)
    folder, root = Path(directory) / cat, Path(p["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
    normal = None

    def infer(identity):
        path = root / identity
        assert sha(path) == entries[identity]["sha256"]
        groups, grid, native, padded, _ = native_groups(teacher, load_image(path), p["frozen_r33"]["config"]["teacher_layers"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = {n: nn_map(token_scores(groups, net(groups))[0].cpu().numpy(), grid, padded, native) for n, net in nets.items()}
        return output, native

    replay = []
    if split != "validation":
        assert all(read(Path(directory) / c / "normal.json")["passed"] for c in p["contract"]["categories"])
        normal = read(folder / "normal.json")
        assert normal["weights_sha256"] == fit["sha256"] and normal["backend"] == backend
        for row in normal["records"][:2]:
            maps, _ = infer(row["id"])
            path = Path(directory) / row["path"]
            assert sha(path) == row["sha256"] and verified(path, row["key"])
            with np.load(path, allow_pickle=False) as z:
                errors = {n: replay_error(a, z[n]) for n, a in maps.items()}
            assert max(errors.values()) <= 1e-5
            replay.append({"id": row["id"], "relative_rms": errors})
    rows = ref["normal"]["records"] if split == "validation" else p["public_records"][cat]
    prior = {r["id"]: r for r in rows}
    order = p["normal_order" if split == "validation" else "public_order"][cat]
    by_arm, records, errors = {n: [] for n in nets}, [], []
    torch.cuda.reset_peak_memory_stats()
    for i, identity in enumerate(order):
        old = prior[identity]
        raw, native = infer(identity)
        assert list(native) == old["native"]
        if split == "validation":
            assert old["label"] == 0
            for name, value in raw.items():
                by_arm[name].append(value)
            path = Path("/results" + p["assets"]["remote_directory"]) / "normal" / old["path"]
            assert sha(path) == old["sha256"] and verified(path, old["key"])
            with np.load(path, allow_pickle=False) as z:
                row_errors = {n: replay_error(raw[n + "_s0"], z[n]) for n in ("mean_std", "mean_hm")}
            assert max(row_errors.values()) <= 1e-5
            errors.append({"id": identity, "relative_rms": row_errors})
        else:
            raw = {n: (a / normal["p95"][n]).astype(np.float32) for n, a in raw.items()}
        path = folder / split / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"policy": p["identity"], "weights": fit["sha256"], "id": identity, "split": split})
        save_npz(path, raw, key)
        records.append({**old, "mask": str(root / entries[identity]["mask"]) if old["mask"] else None,
                        "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": sha(path)})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f"{cat}/{split}: six-head paired seeds {i + 1}/{len(order)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {"records": records, "weights_sha256": fit["sha256"], "seed0_weights_sha256": ref["fit_receipt"]["sha256"],
              "backend": backend, "peak_vram_gib": peak, "optimizer_steps": 0, "frozen_normal_replay": replay}
    if split == "validation":
        p95 = {n: calibration(values, records) for n, values in by_arm.items()}
        p95_errors = {n: abs(p95[n + "_s0"] / ref["normal"]["p95"][n] - 1) for n in ("mean_std", "mean_hm")}
        assert max(p95_errors.values()) <= 1e-6
        result.update(passed=bool(peak <= 60 and all(np.isfinite(v) and v > 0 for v in p95.values())),
                      p95=p95, seed0_normal_replay=errors, seed0_p95_relative_errors=p95_errors)
    baseline.write_json(folder / ("normal.json" if split == "validation" else "inference.json"), result)
    baseline.results.commit()
    return {"passed": result.get("passed", True)}
