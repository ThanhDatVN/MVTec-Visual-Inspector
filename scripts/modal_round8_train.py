"""Full-frame normal-only training, original-separated selection and locked audit."""

from __future__ import annotations

import math
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz


def fit(cat, payload, directory):
    import time

    import numpy as np
    import psutil
    import torch
    import torch.nn.functional as F
    from modal_context_reconstruction import native_groups, networks, reconstruction_loss
    from modal_dinov3_7b_maps import setup
    from modal_round4_features import backend_identity

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    wall_started = time.perf_counter()
    cfg = payload["contract"]
    baseline.data.reload()
    teacher = setup(payload).requires_grad_(False)
    backend = backend_identity()
    if backend != payload["pca_reference"]["categories"][cat]["backend"]:
        raise ValueError("teacher/backend differs from anchor")
    roles = payload["roles"][cat]
    flat = [n for v in roles.values() for n in v]
    if len(set(flat)) != 64 or flat != payload["normal_ids"][cat]:
        raise ValueError("original roles overlap/differ")
    root = Path(payload["data_root"]) / cat / "data"
    entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}

    def load(identity):
        path = root / identity
        row = entries[identity]
        if row["split"] != "train" or row["label"] or hash_file(path) != row["sha256"]:
            raise ValueError("training/holdout must be unchanged original normal")
        return load_image(path)

    # Full RGB frames are preloaded; teacher targets are recomputed per training step.
    images = {n: load(n) for n in roles["fit"]}
    selection = []
    for identity in roles["selection"]:
        groups, _, _, _, _ = native_groups(teacher, load(identity), cfg["teacher_layers"])
        selection.append([g.cpu() for g in groups])
    selection_bytes = sum(g.numel() * g.element_size() for row in selection for g in row)
    del groups
    seed_everything(cfg["seed"])
    nets = {n: net.cuda() for n, net in networks(cfg["decoder"]).items()}
    counts = {n: sum(p.numel() for p in net.parameters()) for n, net in nets.items()}
    assert len(set(counts.values())) == 1
    optimizer = {n: torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
                 for n, net in nets.items()}

    def measure_selection(cached_groups):
        totals = {n: [] for n in nets}
        for net in nets.values():
            net.eval()
        for cached in cached_groups:
            targets = [g.to("cuda") for g in cached]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for n, net in nets.items():
                    totals[n].append(float(reconstruction_loss(targets, net(targets))))
            del targets
        return {n: sum(v) / len(v) for n, v in totals.items()}

    initial = measure_selection(selection)
    best = {n: float("inf") for n in nets}
    best_step, states, history = {}, {}, []
    sampler = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    maximum_rss = psutil.Process().memory_info().rss / 2**30
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    exposure = dict.fromkeys(roles["fit"], 0)
    for step in range(1, cfg["steps"] + 1):
        if time.perf_counter() - wall_started > cfg["execution"]["fit_timeout_seconds"] - 60:
            raise RuntimeError("training soft deadline reached; stop before hard timeout/public")
        if (step - 1) % len(images) == 0:
            order = torch.randperm(len(images), generator=sampler).tolist()
        identity = roles["fit"][order[(step - 1) % len(images)]]
        exposure[identity] += 1
        groups, _, _, _, _ = native_groups(teacher, images[identity], cfg["teacher_layers"])
        if step <= cfg["warmup_steps"]:
            lr = cfg["learning_rate"] * step / cfg["warmup_steps"]
        else:
            progress = (step - cfg["warmup_steps"]) / (cfg["steps"] - cfg["warmup_steps"])
            lr = cfg["learning_rate"] * (cfg["final_lr_ratio"] + (1 - cfg["final_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2)
        losses = {}
        for n, net in nets.items():
            torch.manual_seed(10000 + step)
            net.train()
            for group in optimizer[n].param_groups:
                group["lr"] = lr
            optimizer[n].zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = reconstruction_loss(groups, net(groups))
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer[n].step()
            losses[n] = float(loss.detach())
        del groups, loss
        if step % cfg["checkpoint_interval"] == 0:
            measured = measure_selection(selection)
            for n, value in measured.items():
                if not np.isfinite(value):
                    raise ValueError("nonfinite selection loss")
                if value < best[n]:
                    best[n], best_step[n] = value, step
                    states[n] = {k: v.detach().cpu().numpy().copy() for k, v in nets[n].state_dict().items()}
            maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss / 2**30)
            history.append({"step": step, "lr": lr, "train_loss": losses, "selection_loss": measured,
                            "elapsed_train_seconds": time.perf_counter() - started})
            baseline.write_json(Path(directory) / cat / "training-progress.json",
                                {"status": "running", "step": step, "history": history,
                                 "selected_loss": best, "selected_step": best_step,
                                 "test_images_opened": 0})
            baseline.results.commit()
            print(f"{cat}: paired reconstruction {step}/{cfg['steps']}, selection={measured}", flush=True)
    if set(states) != set(nets) or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("selection/teacher freeze failed")
    arrays = {n + "/" + k: v for n, state in states.items() for k, v in state.items()}
    key = fingerprint({"payload": payload["identity"], "cat": cat, "roles": roles})
    path = Path(directory) / cat / "weights.npz"
    save_npz(path, arrays, key)
    weights_sha = hash_file(path)
    # Weights are now locked. Audit originals are opened for the first time below.
    for n, net in nets.items():
        net.load_state_dict({k: torch.as_tensor(v, device="cuda") for k, v in states[n].items()})
        net.eval().requires_grad_(False)
    del states, arrays, selection, images, optimizer
    audit = {n: {"losses": [], "prediction_teacher_spatial_std_ratios": []} for n in nets}
    audit_records = []
    for identity in roles["audit"]:
        groups, grid, _, _, _ = native_groups(teacher, load(identity), cfg["teacher_layers"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for n, net in nets.items():
                predicted = net(groups)
                audit[n]["losses"].append(float(reconstruction_loss(groups, predicted)))
                ratios = [float(F.normalize(b.float(), dim=-1).std(dim=1).mean() /
                                F.normalize(a.float(), dim=-1).std(dim=1).mean().clamp_min(1e-12))
                          for a, b in zip(groups, predicted)]
                audit[n]["prediction_teacher_spatial_std_ratios"].append(ratios)
        audit_records.append({"id": identity, "grid": list(grid)})
        del groups, predicted
    checks = {}
    for n in nets:
        ratio = best[n] / initial[n]
        mean_audit = sum(audit[n]["losses"]) / 8
        std_ratio = min(sum(v[i] for v in audit[n]["prediction_teacher_spatial_std_ratios"]) / 8 for i in range(2))
        checks[n] = {"selected_initial_loss_ratio": ratio, "mean_audit_loss": mean_audit,
                     "minimum_group_mean_audit_spatial_std_ratio": std_ratio,
                     "passed": bool(np.isfinite([ratio, mean_audit, std_ratio]).all() and
                                    ratio <= cfg["normal_gate"]["maximum_selected_initial_loss_ratio"] and
                                    mean_audit <= cfg["normal_gate"]["maximum_audit_loss"] and
                                    std_ratio >= cfg["normal_gate"]["minimum_audit_prediction_teacher_spatial_std_ratio"])}
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {"status": "completed", "passed": all(c["passed"] for c in checks.values()) and peak <= cfg["normal_gate"]["maximum_vram_gib"],
              "backend": backend, "key": key, "sha256": weights_sha, "roles": roles, "parameter_counts": counts,
              "initial_selection_loss": initial, "selected_loss": best, "selected_step": best_step,
              "history": history, "audit": audit, "audit_records": audit_records, "checks": checks,
              "fit_full_frame_exposure_counts": exposure, "selection_host_cache_bytes": selection_bytes,
              "maximum_observed_host_rss_gib": maximum_rss, "peak_vram_gib": peak,
              "optimizer_steps_per_head": cfg["steps"], "audit_opened_after_weight_lock": True,
              "teacher_frozen": True, "test_images_opened": 0, "validation_images_opened": 0,
              "scope": "Normal learning/noncollapse gates; not anomaly accuracy or independent whole-pipeline holdout"}
    baseline.write_json(Path(directory) / cat / "fit-receipt.json", result)
    baseline.results.commit()
    return {"passed": result["passed"]}
