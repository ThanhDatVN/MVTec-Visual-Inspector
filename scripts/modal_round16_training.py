"""Paired seed0 standard/mining fit on the preregistered48/8/8 normal roles."""
from __future__ import annotations

import math
import time
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz
from modal_round14_common import sha


def fit(cat, p, directory):
    import numpy as np
    import psutil
    import torch
    import torch.nn.functional as F
    from modal_context_reconstruction import reconstruction_loss
    from modal_round13_cache import fill_cache, load_teacher, target
    from modal_routing_gradient import hard_loss, networks

    started = time.perf_counter()
    cfg, roles = p["contract"], p["roles"][cat]
    teacher, backend = load_teacher(cat, p)
    cache, receipt = fill_cache(teacher, cat, p)
    assert receipt["records"] == p["profile_records"][cat]
    seeds = p["design"].get("seeds", [0])
    assert seeds in ([0], [1, 2])

    def field(method, seed):
        return "mean_" + method + ("" if seeds == [0] else f"_s{seed}")

    nets = {}
    for seed in seeds:
        torch.manual_seed(seed)
        created = networks(p["decoder"])
        for method in ("std", "hm"):
            nets[field(method, seed)] = created["mean_" + method].cuda()
        assert all(torch.equal(v, nets[field("hm", seed)].state_dict()[k]) for k, v in nets[field("std", seed)].state_dict().items())
    del created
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
        return {n: float(np.mean(v)) for n, v in losses.items()}

    initial, best = select(cache), dict.fromkeys(nets, float("inf"))
    states, selected_step, history = {}, {}, []
    samplers = {s: torch.Generator(device="cpu").manual_seed(s) for s in seeds}
    exposures = {s: dict.fromkeys(roles["fit"], 0) for s in seeds}
    draws, orders, maximum_rss = {s: [] for s in seeds}, {}, receipt["maximum_observed_rss_gib"]
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 501):
        if time.perf_counter() - started > cfg["execution"]["worker_seconds"] - 45:
            raise RuntimeError("training soft deadline reached")
        if step <= 25:
            lr = cfg["learning_rate"] * step / 25
        else:
            lr = cfg["learning_rate"] * (.1 + .9 * (1 + math.cos(math.pi * (step - 25) / 475)) / 2)
        train_loss = {}
        for seed in seeds:
            if (step - 1) % 48 == 0:
                orders[seed] = torch.randperm(48, generator=samplers[seed]).tolist()
            identity = roles["fit"][orders[seed][(step - 1) % 48]]
            dropout_seed = 10000 + 1000 * seed + step
            exposures[seed][identity] += 1
            draws[seed].append({"id": identity, "dropout_seed": dropout_seed})
            groups = [g.to("cuda") for g in cache[identity]["groups"]]
            for method in ("std", "hm"):
                name = field(method, seed)
                net = nets[name]
                torch.manual_seed(dropout_seed)
                net.train()
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions = net(groups)
                    loss = hard_loss(groups, predictions, .8, .1) if method == "hm" else reconstruction_loss(groups, predictions)
                assert bool(torch.isfinite(loss))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                train_loss[name] = float(loss.detach())
            del groups, predictions, loss
        maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss / 2**30)
        assert maximum_rss <= 56
        if step % 100 == 0:
            losses = select(cache)
            for name, value in losses.items():
                assert np.isfinite(value)
                if value < best[name]:
                    best[name], selected_step[name] = value, step
                    states[name] = {k: v.detach().cpu().numpy().copy() for k, v in nets[name].state_dict().items()}
            history.append({"step": step, "lr": lr, "train_loss": train_loss, "selection_loss": losses})
            baseline.write_json(Path(directory) / cat / "training-progress.json", {"step": step, "history": history})
            baseline.results.commit()
            print(f"{cat}: paired seeds{seeds} step{step}/500 {losses}", flush=True)
    assert all(sum(v.values()) == 500 and set(v.values()) == {10, 11} for v in exposures.values())
    key = fingerprint({"policy": p["identity"], "cat": cat, "roles": roles, "seeds": seeds})
    path = Path(directory) / cat / "weights.npz"
    save_npz(path, {n + "/" + k: v for n, values in states.items() for k, v in values.items()}, key)
    for name, net in nets.items():
        net.load_state_dict({k: torch.as_tensor(v, device="cuda") for k, v in states[name].items()}, strict=True)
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
                    F.normalize(g.float(), dim=-1).std(dim=1).mean().clamp_min(1e-12)) for g, pred in zip(groups, predictions)])
        del groups, predictions
    checks = {}
    for name in nets:
        ratio, audit_loss = best[name] / initial[name], float(np.mean(audit[name]["losses"]))
        spatial = min(float(np.mean([r[g] for r in audit[name]["std_ratios"]])) for g in range(2))
        checks[name] = {"selected_initial_loss_ratio": ratio, "mean_audit_loss": audit_loss, "minimum_group_audit_spatial_std_ratio": spatial,
                        "passed": bool(np.isfinite([ratio, audit_loss, spatial]).all() and ratio <= .6 and audit_loss <= .6 and spatial >= .05)}
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {"passed": all(r["passed"] for r in checks.values()) and peak <= 60 and maximum_rss <= 56,
              "backend": backend, "roles": roles, "key": key, "sha256": sha(path), "initial_selection_loss": initial,
              "selected_loss": best, "selected_step": selected_step, "history": history, "audit": audit, "checks": checks,
              "cache": receipt, "cache_matches_fresh_profile_all56": True, "paired_initialization_equal": True,
              "paired_draw_sha256": {s: fingerprint(v) for s, v in draws.items()}, "exposure_counts": exposures, "optimizer_steps_per_head": 500,
              "audit_opened_after_weight_lock": True, "parameter_counts": {n: sum(v.numel() for v in net.parameters()) for n, net in nets.items()},
              "maximum_observed_host_rss_gib": maximum_rss, "peak_vram_gib": peak, "public_rgb_opened": 0, "validation_rgb_opened": 0}
    baseline.write_json(Path(directory) / cat / "fit-receipt.json", result)
    baseline.results.commit()
    return {"passed": result["passed"]}
