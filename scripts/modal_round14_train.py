"""Two new seeds, each with paired mean/standard and mean/hard-mining heads."""
from __future__ import annotations

import math
import time
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz


def fit(cat, p, directory):
    import numpy as np
    import psutil
    import torch
    import torch.nn.functional as F
    from modal_context_reconstruction import reconstruction_loss
    from modal_round13_cache import fill_cache, load_teacher, target
    from modal_routing_gradient import gpu_fixture, hard_loss, networks

    from inspector.utils.hashing import hash_file

    started = time.perf_counter()
    cfg, design, roles = p["contract"], p["design"], p["roles"][cat]
    teacher, backend = load_teacher(cat, p)
    fixture = gpu_fixture(p["decoder"])
    cache, receipt = fill_cache(teacher, cat, p)
    assert receipt["records"] == p["profile_records"][cat]
    nets = {}
    for seed in design["seeds"]:
        torch.manual_seed(seed)
        created = networks(p["decoder"])
        for name in ("mean_std", "mean_hm"):
            nets[f"{name}_s{seed}"] = created[name].cuda()
        assert all(torch.equal(v, nets[f"mean_hm_s{seed}"].state_dict()[k]) for k, v in nets[f"mean_std_s{seed}"].state_dict().items())
    del created
    assert list(nets) == design["arms"]
    optimizers = {n: torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]) for n, net in nets.items()}

    def select(cached_targets):
        for net in nets.values():
            net.eval()
        losses = {n: [] for n in nets}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for identity in roles["selection"]:
                groups = [g.to("cuda") for g in cached_targets[identity]["groups"]]
                for name, net in nets.items():
                    losses[name].append(float(reconstruction_loss(groups, net(groups))))
                del groups
        return {n: float(np.mean(v)) for n, v in losses.items()}

    initial, best = select(cache), dict.fromkeys(nets, float("inf"))
    states, selected_step, history, orders = {}, {}, [], {}
    samplers = {s: torch.Generator(device="cpu").manual_seed(s) for s in design["seeds"]}
    exposures = {s: dict.fromkeys(roles["fit"], 0) for s in design["seeds"]}
    draws = {s: [] for s in design["seeds"]}
    maximum_rss = receipt["maximum_observed_rss_gib"]
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, design["steps"] + 1):
        if time.perf_counter() - started > cfg["execution"]["fit_timeout_seconds"] - 45:
            raise RuntimeError("training soft deadline reached")
        if step <= cfg["warmup_steps"]:
            lr = cfg["learning_rate"] * step / cfg["warmup_steps"]
        else:
            progress = (step - cfg["warmup_steps"]) / (design["steps"] - cfg["warmup_steps"])
            lr = cfg["learning_rate"] * (cfg["final_lr_ratio"] + (1 - cfg["final_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2)
        train_losses = {}
        for seed in design["seeds"]:
            if (step - 1) % 48 == 0:
                orders[seed] = torch.randperm(48, generator=samplers[seed]).tolist()
            identity = roles["fit"][orders[seed][(step - 1) % 48]]
            dropout_seed = 10000 + 1000 * seed + step
            exposures[seed][identity] += 1
            draws[seed].append({"id": identity, "dropout_seed": dropout_seed})
            groups = [g.to("cuda") for g in cache[identity]["groups"]]
            for method in ("std", "hm"):
                name = f"mean_{method}_s{seed}"
                net, optimizer = nets[name], optimizers[name]
                torch.manual_seed(dropout_seed)
                net.train()
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions = net(groups)
                    loss = hard_loss(groups, predictions, design["hard_fraction"], design["easy_gradient"]) if method == "hm" else reconstruction_loss(groups, predictions)
                assert bool(torch.isfinite(loss))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                train_losses[name] = float(loss.detach())
            del groups, predictions, loss
        maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss / 2**30)
        assert maximum_rss <= 56
        if step % cfg["checkpoint_interval"] == 0:
            losses = select(cache)
            for name, value in losses.items():
                assert np.isfinite(value)
                if value < best[name]:
                    best[name], selected_step[name] = value, step
                    states[name] = {k: v.detach().cpu().numpy().copy() for k, v in nets[name].state_dict().items()}
            history.append({"step": step, "lr": lr, "train_loss": train_losses, "selection_loss": losses,
                            "elapsed_seconds_including_cache": time.perf_counter() - started})
            baseline.write_json(Path(directory) / cat / "training-progress.json", {"step": step, "history": history, "public_rgb_opened": 0})
            baseline.results.commit()
            print(f"{cat}: paired seeds1/2 step{step}/500 selection={losses}", flush=True)
    assert all(p.grad is None for p in teacher.parameters()) and set(states) == set(nets)
    assert all(sum(rows.values()) == 500 for rows in exposures.values())
    key = fingerprint({"policy": p["identity"], "cat": cat, "roles": roles, "seeds": design["seeds"]})
    path = Path(directory) / cat / "weights.npz"
    save_npz(path, {name + "/" + k: a for name, rows in states.items() for k, a in rows.items()}, key)
    weights_sha = hash_file(path)
    for name, net in nets.items():
        net.load_state_dict({k: torch.as_tensor(a, device="cuda") for k, a in states[name].items()}, strict=True)
        net.eval().requires_grad_(False)
        optimizers[name].zero_grad(set_to_none=True)
    del cache, states, optimizers, optimizer
    audit = {n: {"losses": [], "std_ratios": []} for n in nets}
    for identity in roles["audit"]:
        groups, _, _, _ = target(teacher, cat, identity, p)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, net in nets.items():
                predictions = net(groups)
                audit[name]["losses"].append(float(reconstruction_loss(groups, predictions)))
                audit[name]["std_ratios"].append([float(F.normalize(pred.float(), dim=-1).std(dim=1).mean() /
                    F.normalize(f.float(), dim=-1).std(dim=1).mean().clamp_min(1e-12)) for f, pred in zip(groups, predictions)])
        del groups, predictions
    checks = {}
    gate = cfg["normal_gate"]
    peak = torch.cuda.max_memory_allocated() / 2**30
    for name in nets:
        ratio, audit_loss = best[name] / initial[name], float(np.mean(audit[name]["losses"]))
        spatial = min(float(np.mean([r[g] for r in audit[name]["std_ratios"]])) for g in range(2))
        checks[name] = {"selected_initial_loss_ratio": ratio, "mean_audit_loss": audit_loss, "minimum_group_audit_spatial_std_ratio": spatial,
                        "passed": bool(np.isfinite([ratio, audit_loss, spatial]).all() and ratio <= gate["maximum_selected_initial_loss_ratio"]
                                       and audit_loss <= gate["maximum_audit_loss"] and spatial >= gate["minimum_audit_prediction_teacher_spatial_std_ratio"])}
    result = {"passed": all(r["passed"] for r in checks.values()) and peak <= 60 and maximum_rss <= 56,
              "backend": backend, "key": key, "sha256": weights_sha, "roles": roles, "initial_selection_loss": initial,
              "selected_loss": best, "selected_step": selected_step, "history": history, "audit": audit, "checks": checks,
              "cache": receipt, "cache_matches_r40_all_56": True, "fixture": fixture,
              "parameter_counts": {n: sum(v.numel() for v in net.parameters()) for n, net in nets.items()},
              "fit_full_frame_exposure_counts": exposures, "paired_draw_sha256": {s: fingerprint(rows) for s, rows in draws.items()},
              "paired_initialization_equal": True, "optimizer_steps_per_head": 500, "audit_opened_after_weight_lock": True,
              "maximum_observed_host_rss_gib": maximum_rss, "peak_vram_gib": peak, "validation_rgb_opened": 0, "public_rgb_opened": 0}
    baseline.write_json(Path(directory) / cat / "fit-receipt.json", result)
    baseline.results.commit()
    return {"passed": result["passed"]}
