"""Frozen paired-head normal/public queries; native geometry and own normal tails."""
from __future__ import annotations

from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round14_common import read, sha


def models(cat, p):
    import numpy as np
    import torch
    from modal_round13_cache import load_teacher
    from modal_routing_gradient import networks

    teacher, backend = load_teacher(cat, p)
    folder = Path("/results" + p["trained_parent"]["directory"])
    receipt = folder / cat / "fit-receipt.json"
    assert sha(receipt) == p["trained_parent"]["sha256"][cat]
    fit = read(receipt)
    path = folder / cat / "weights.npz"
    assert fit["passed"] and fit["backend"] == backend and sha(path) == fit["sha256"] and verified(path, fit["key"])
    nets = {}
    with np.load(path, allow_pickle=False) as z:
        for name in fit["parameter_counts"]:
            net = networks(p["decoder"])["mean_std"]
            net.load_state_dict({k: torch.as_tensor(z[name + "/" + k].copy()) for k in net.state_dict()}, strict=True)
            nets[name] = net.cuda().eval().requires_grad_(False)
    return teacher, nets, fit, backend


def compute(cat, split, p, directory):
    import numpy as np
    import torch
    from modal_context_reconstruction import native_groups, token_scores
    from modal_local_subspaces import replay_error
    from modal_round7_nn import calibration, nn_map
    from modal_tail_calibration import normal_tail

    from inspector.data.transforms import load_image

    teacher, nets, fit, backend = models(cat, p)
    folder, root = Path(directory) / cat, Path(p["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
    normal = read(folder / "normal.json") if split != "validation" else None
    if normal:
        assert all(read(Path(directory) / c / "calibration.json")["passed"] for c in p["all_categories"])
        assert all(read(Path(directory) / c / "replay.json")["passed"] for c in p["known_categories"])

    def infer(identity):
        path = root / identity
        assert sha(path) == entries[identity]["sha256"]
        groups, grid, native, padded, _ = native_groups(teacher, load_image(path), p["frozen_r33"]["config"]["teacher_layers"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            raw = {n: nn_map(token_scores(groups, net(groups))[0].cpu().numpy(), grid, padded, native) for n, net in nets.items()}
        return raw, native

    replay = []
    if normal:
        for row in normal["records"][:2]:
            maps, _ = infer(row["id"])
            path = Path(directory) / row["path"]
            assert sha(path) == row["sha256"] and verified(path, row["key"])
            with np.load(path, allow_pickle=False) as z:
                errors = {n: replay_error(value, z[n]) for n, value in maps.items()}
            assert max(errors.values()) <= 1e-5
            replay.append({"id": row["id"], "relative_rms": errors})
    order = p["normal_order" if split == "validation" else "public_order"][cat]
    by_arm, records = {n: [] for n in nets}, []
    torch.cuda.reset_peak_memory_stats()
    for i, identity in enumerate(order):
        entry = entries[identity]
        assert entry["split"] == split and (split != "validation" or not entry["label"])
        raw, native = infer(identity)
        if normal:
            raw = {n: (a / normal["p95"][n]).astype(np.float32) for n, a in raw.items()}
        else:
            for n, a in raw.items():
                by_arm[n].append(a)
        target = folder / split / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"policy": p["identity"], "weights": fit["sha256"], "id": identity, "split": split})
        save_npz(target, raw, key)
        records.append({"id": identity, "native": list(native), "label": entry["label"],
                        "mask": str(root / entry["mask"]) if entry["mask"] else None,
                        "path": target.relative_to(Path(directory)).as_posix(), "key": key, "sha256": sha(target)})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 40 == 0:
            print(f"{cat}/{split}: frozen paired heads {i + 1}/{len(order)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {"records": records, "backend": backend, "weights_sha256": fit["sha256"], "peak_vram_gib": peak,
              "optimizer_steps": 0, "frozen_normal_replay": replay}
    if not normal:
        p95 = {n: calibration(values, records) for n, values in by_arm.items()}
        tails = {n: normal_tail(records, lambda row, n=n: (by_arm[n][records.index(row)] / p95[n]).astype(np.float32)) for n in nets}
        assert all(abs(t["q95"] - 1) <= .001 for t in tails.values())
        result.update(passed=bool(peak <= 60 and all(np.isfinite(v) and v > 0 for v in p95.values())),
                      p95=p95, tails=tails, public_rgb_opened=0)
    baseline.write_json(folder / ("normal.json" if not normal else "inference.json"), result)
    baseline.results.commit()
    return {"passed": result.get("passed", True)}
