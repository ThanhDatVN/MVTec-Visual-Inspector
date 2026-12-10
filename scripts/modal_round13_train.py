"""Four paired heads, fixed normal cache, normal-only selection and locked audit."""
from __future__ import annotations

import math
import time
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz


def fit(cat, payload, directory):
    import numpy as np
    import psutil
    import torch
    import torch.nn.functional as F
    from modal_context_reconstruction import reconstruction_loss
    from modal_round11_common import frozen_folder
    from modal_round13_cache import fill_cache, load_teacher, target
    from modal_routing_gradient import loss_for, networks

    from inspector.utils.hashing import hash_file

    started_all = time.perf_counter()
    cfg, design = payload["contract"], payload["design"]
    teacher, backend = load_teacher(cat, payload)
    cache, cache_receipt = fill_cache(teacher, cat, payload)
    torch.manual_seed(0)
    nets = {n: net.cuda() for n, net in networks(payload["decoder"]).items()}
    optimizers = {n: torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]) for n, net in nets.items()}
    roles = payload["roles"][cat]

    def selection(cached_targets):
        for net in nets.values():
            net.eval()
        totals = {n: [] for n in nets}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for identity in roles["selection"]:
                groups = [g.to("cuda") for g in cached_targets[identity]["groups"]]
                for name, net in nets.items():
                    totals[name].append(float(reconstruction_loss(groups, net(groups))))
                del groups
        return {n: float(np.mean(a)) for n, a in totals.items()}

    initial = selection(cache)
    best = {n: float("inf") for n in nets}
    states, best_step, history = {}, {}, []
    sampler = torch.Generator(device="cpu").manual_seed(0)
    exposure = dict.fromkeys(roles["fit"], 0)
    maximum_rss = cache_receipt["maximum_observed_rss_gib"]
    torch.cuda.reset_peak_memory_stats()
    started_train = time.perf_counter()
    for step in range(1, design["steps"] + 1):
        if time.perf_counter() - started_all > cfg["execution"]["fit_timeout_seconds"] - 45:
            raise RuntimeError("training soft deadline reached before hard timeout/public")
        if (step - 1) % 48 == 0:
            order = torch.randperm(48, generator=sampler).tolist()
        identity = roles["fit"][order[(step - 1) % 48]]
        exposure[identity] += 1
        groups = [g.to("cuda") for g in cache[identity]["groups"]]
        if step <= cfg["warmup_steps"]:
            lr = cfg["learning_rate"] * step / cfg["warmup_steps"]
        else:
            progress = (step - cfg["warmup_steps"]) / (design["steps"] - cfg["warmup_steps"])
            lr = cfg["learning_rate"] * (cfg["final_lr_ratio"] + (1 - cfg["final_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2)
        losses = {}
        for name, net in nets.items():
            torch.manual_seed(10000 + step)
            net.train()
            optimizers[name].zero_grad(set_to_none=True)
            for group in optimizers[name].param_groups:
                group["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_for(name, groups, net(groups), design)
            assert bool(torch.isfinite(loss))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizers[name].step()
            losses[name] = float(loss.detach())
        del groups, loss
        maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss / 2**30)
        if maximum_rss > 56:
            raise RuntimeError("training host RSS exceeded56GiB")
        if step % cfg["checkpoint_interval"] == 0:
            measured = selection(cache)
            for name, value in measured.items():
                assert np.isfinite(value)
                if value < best[name]:
                    best[name], best_step[name] = value, step
                    states[name] = {k: v.detach().cpu().numpy().copy() for k, v in nets[name].state_dict().items()}
            history.append({"step": step, "lr": lr, "train_loss": losses, "selection_loss": measured,
                            "elapsed_training_seconds": time.perf_counter() - started_train})
            baseline.write_json(Path(directory) / cat / "training-progress.json", {"step": step, "history": history,
                                "selected_step": best_step, "selected_loss": best, "public_rgb_opened": 0})
            baseline.results.commit()
            print(f"{cat}: four paired heads {step}/500, selection={measured}", flush=True)
    assert set(states) == set(nets) and all(p.grad is None for p in teacher.parameters())
    old_folder, old_fit = frozen_folder(cat, payload)
    assert exposure == old_fit["fit_full_frame_exposure_counts"]
    with np.load(old_folder / "weights.npz", allow_pickle=False) as z:
        historical_difference = max(float(np.abs(a - z["pointwise/" + n]).max()) for n, a in states["mean_std"].items())
    path = Path(directory) / cat / "weights.npz"
    key = fingerprint({"policy": payload["identity"], "cat": cat, "roles": roles})
    save_npz(path, {name + "/" + n: a for name, arrays in states.items() for n, a in arrays.items()}, key)
    sha = hash_file(path)
    # Every checkpoint is selected and saved before opening any audit original.
    for name, net in nets.items():
        net.load_state_dict({k: torch.as_tensor(a, device="cuda") for k, a in states[name].items()}, strict=True)
        net.eval().requires_grad_(False)
        optimizers[name].zero_grad(set_to_none=True)
    del cache, states, optimizers
    audit = {n: {"losses": [], "std_ratios": []} for n in nets}
    for identity in roles["audit"]:
        groups, _, _, _ = target(teacher, cat, identity, payload)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, net in nets.items():
                predictions = net(groups)
                audit[name]["losses"].append(float(reconstruction_loss(groups, predictions)))
                audit[name]["std_ratios"].append([float(F.normalize(p.float(), dim=-1).std(dim=1).mean() /
                    F.normalize(f.float(), dim=-1).std(dim=1).mean().clamp_min(1e-12)) for f, p in zip(groups, predictions)])
        del groups, predictions
    checks = {}
    gate = cfg["normal_gate"]
    peak = torch.cuda.max_memory_allocated() / 2**30
    for name in nets:
        ratio = best[name] / initial[name]
        audit_loss = float(np.mean(audit[name]["losses"]))
        std_ratio = min(float(np.mean([r[g] for r in audit[name]["std_ratios"]])) for g in range(2))
        checks[name] = {"selected_initial_loss_ratio": ratio, "mean_audit_loss": audit_loss,
                        "minimum_group_audit_spatial_std_ratio": std_ratio,
                        "passed": bool(np.isfinite([ratio, audit_loss, std_ratio]).all() and ratio <= gate["maximum_selected_initial_loss_ratio"]
                            and audit_loss <= gate["maximum_audit_loss"] and std_ratio >= gate["minimum_audit_prediction_teacher_spatial_std_ratio"])}
    passed = all(r["passed"] for r in checks.values()) and peak <= 60 and maximum_rss <= 56
    result = {"passed": passed, "backend": backend, "key": key, "sha256": sha, "roles": roles,
              "parameter_counts": {n: sum(p.numel() for p in net.parameters()) for n, net in nets.items()},
              "initial_selection_loss": initial, "selected_loss": best, "selected_step": best_step, "history": history,
              "audit": audit, "checks": checks, "cache": cache_receipt, "maximum_observed_host_rss_gib": maximum_rss,
              "peak_vram_gib": peak, "fit_full_frame_exposure_counts": exposure, "optimizer_steps_per_head": design["steps"],
              "historical_pointwise_selected_state_max_abs_difference": historical_difference,
              "audit_opened_after_weight_lock": True, "validation_rgb_opened": 0, "public_rgb_opened": 0,
              "scope": "Four fresh paired heads, standard selection loss; historical-state difference is reported, not assumed zero. No anomaly-quality claim before the separate screen"}
    baseline.write_json(Path(directory) / cat / "fit-receipt.json", result)
    baseline.results.commit()
    return {"passed": passed}
