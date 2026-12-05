"""Complete normal target cache and exact initial-control update parity."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import modal_baseline as baseline


def load_teacher(cat, payload):
    from modal_dinov3_7b_maps import setup
    from modal_round4_features import backend_identity

    baseline.data.reload()
    teacher = setup(payload).requires_grad_(False)
    backend = backend_identity()
    assert backend == payload["pca_reference"]["categories"][cat]["backend"]
    return teacher, backend


def target(teacher, cat, identity, payload):
    from modal_context_reconstruction import native_groups

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    entry = next(r for r in payload["manifests"][cat]["entries"] if r["id"] == identity)
    assert entry["split"] == "train" and not entry["label"]
    path = Path(payload["data_root"]) / cat / "data" / identity
    assert hash_file(path) == entry["sha256"]
    groups, grid, native, padded, _ = native_groups(teacher, load_image(path), payload["frozen_r33"]["config"]["teacher_layers"])
    return groups, grid, native, padded


def fill_cache(teacher, cat, payload):
    import numpy as np
    import psutil
    import torch

    roles = payload["roles"][cat]
    ids = roles["fit"] + roles["selection"]
    assert len(ids) == len(set(ids)) == 56 and not set(ids) & set(roles["audit"])
    cache, records, teacher_times = {}, [], []
    maximum_rss, started = psutil.Process().memory_info().rss / 2**30, time.perf_counter()
    for i, identity in enumerate(ids):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        groups, grid, native, padded = target(teacher, cat, identity, payload)
        torch.cuda.synchronize()
        teacher_times.append(time.perf_counter() - tick)
        cpu = [g.cpu() for g in groups]
        returned = [g.to("cuda") for g in cpu]
        assert all(torch.equal(a, b) and a.stride() == b.stride() for a, b in zip(groups, returned))
        hashes = []
        for g in cpu:
            a = g.numpy()
            flat = a.ravel(order="K")
            assert np.shares_memory(a, flat)
            hashes.append(hashlib.sha256(memoryview(flat).cast("B")).hexdigest())
        cache[identity] = {"groups": cpu, "grid": grid, "native": native, "padded": padded}
        records.append({"id": identity, "role": "fit" if identity in roles["fit"] else "selection", "grid": list(grid),
                        "shape": [list(g.shape) for g in cpu], "strides": [list(g.stride()) for g in cpu],
                        "sha256_physical_dense_f32": hashes, "roundtrip_bit_equal_and_strides_equal": True,
                        "bytes": sum(g.numel() * g.element_size() for g in cpu)})
        del groups, returned, a, flat, g
        maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss / 2**30)
        if maximum_rss > 56:
            raise RuntimeError("normal cache RSS exceeded56GiB")
        if i % 16 == 0:
            print(f"{cat}: full F32 normal cache {i + 1}/56, RSS={maximum_rss:.2f}GiB", flush=True)
    return cache, {"records": records, "bytes": sum(r["bytes"] for r in records), "fill_seconds": time.perf_counter() - started,
                   "teacher_seconds_including_RGB_verification": teacher_times, "maximum_observed_rss_gib": maximum_rss,
                   "audit_rgb_opened": 0, "validation_rgb_opened": 0, "public_rgb_opened": 0, "pinned_memory": False}


def update_parity(fresh, cached, cfg):
    import torch
    from modal_context_reconstruction import networks as original_networks
    from modal_context_reconstruction import reconstruction_loss
    from modal_routing_gradient import networks

    torch.manual_seed(0)
    original = original_networks(cfg)["pointwise"].cuda()
    torch.manual_seed(0)
    changed = networks(cfg)["mean_std"].cuda()
    assert all(torch.equal(v, changed.state_dict()[k]) for k, v in original.state_dict().items())
    models = [original, changed]
    losses, gradients = [], []
    for net, inputs in zip(models, (fresh, cached)):
        net.train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.0002, weight_decay=.0001)
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(10001)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = reconstruction_loss(inputs, net(inputs))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        gradients.append({k: p.grad.detach().clone() for k, p in net.named_parameters()})
        losses.append(float(loss))
        optimizer.step()
    errors = {"loss": abs(losses[0] - losses[1]),
              "gradient": max(float((v - gradients[1][k]).abs().max()) for k, v in gradients[0].items()),
              "one_adamw_update": max(float((v - changed.state_dict()[k]).abs().max()) for k, v in original.state_dict().items())}
    assert max(errors.values()) == 0
    return errors


def profile(cat, payload, directory):
    import psutil
    import torch
    from modal_routing_gradient import gpu_fixture, loss_for, networks

    teacher, backend = load_teacher(cat, payload)
    fixture = gpu_fixture(payload["decoder"])
    torch.cuda.reset_peak_memory_stats()
    cache, receipt = fill_cache(teacher, cat, payload)
    first = payload["roles"][cat]["fit"][0]
    fresh, _, _, _ = target(teacher, cat, first, payload)
    cached = [g.to("cuda") for g in cache[first]["groups"]]
    parity = update_parity(fresh, cached, payload["decoder"])
    del fresh, cached
    torch.manual_seed(0)
    nets = {n: net.cuda() for n, net in networks(payload["decoder"]).items()}
    optimizers = {n: torch.optim.AdamW(net.parameters(), lr=.0002, weight_decay=.0001) for n, net in nets.items()}
    elapsed, history = [], []
    for step in range(6):
        torch.cuda.synchronize()
        started = time.perf_counter()
        groups = [g.to("cuda") for g in cache[first]["groups"]]
        losses = {}
        for name, net in nets.items():
            net.train()
            optimizers[name].zero_grad(set_to_none=True)
            torch.manual_seed(10001 + step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_for(name, groups, net(groups), payload["design"])
            assert bool(torch.isfinite(loss))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizers[name].step()
            losses[name] = float(loss.detach())
        del groups, loss
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        if step >= 3:
            elapsed.append(seconds)
        history.append(losses)
        receipt["maximum_observed_rss_gib"] = max(receipt["maximum_observed_rss_gib"], psutil.Process().memory_info().rss / 2**30)
    # Measure the complete8-original selection pass, all four heads, including transfer.
    for net in nets.values():
        net.eval()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for identity in payload["roles"][cat]["selection"]:
            targets = [g.to("cuda") for g in cache[identity]["groups"]]
            for net in nets.values():
                loss_for("mean_std", targets, net(targets), payload["design"])
            del targets
    torch.cuda.synchronize()
    selection_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2**30
    gate = payload["contract"]["gates"]
    passed = (max(elapsed) <= gate["maximum_four_head_cache_step_seconds"] and peak <= gate["maximum_vram_gib"]
              and receipt["maximum_observed_rss_gib"] <= gate["maximum_host_rss_gib"])
    assert all(p.grad is None for p in teacher.parameters())
    result = {"passed": passed, "backend": backend, "fixture": fixture, "cache": receipt, "cache_control_update_parity": parity,
              "four_head_step_seconds": elapsed, "selection8_four_head_seconds": selection_seconds,
              "temporary_loss_history": history, "peak_vram_gib": peak, "temporary_optimizer_steps_per_head": 6,
              "temporary_weights_discarded": True, "scope": "Full56 cache bytes/RSS measured; no audit/public/validation or anomaly quality claim"}
    baseline.write_json(Path(directory) / cat / "profile.json", result)
    baseline.results.commit()
    return {"passed": passed}
