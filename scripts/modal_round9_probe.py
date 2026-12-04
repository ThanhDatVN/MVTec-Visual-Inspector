"""Normal-only early-stop/cache parity and timing probes; main PCA uses full backbone."""

from __future__ import annotations

from pathlib import Path

import modal_baseline as baseline


def fast_groups(model, image, layers):
    import numpy as np
    import torch

    from inspector.data.transforms import ImageTransform

    h, w = image.shape[:2]
    padded = np.pad(image, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode="edge")
    tensor = torch.as_tensor(ImageTransform(mode="none", long_side=None).normalize_image(padded)[None],
                             device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        values = model.forward_intermediates(tensor, indices=layers, norm=True, stop_early=True,
                                            output_fmt="NCHW", intermediates_only=True)
        raw = [a[0].permute(1, 2, 0).reshape(-1, 4096) for a in values]
        return [(raw[0].float() + raw[1].float())[None] / 2,
                (raw[2].float() + raw[3].float())[None] / 2]


def smoke_compute(payload, directory):
    import copy
    import time

    import numpy as np
    import torch
    from modal_context_reconstruction import native_groups, networks, reconstruction_loss
    from modal_dinov3_7b_maps import setup
    from modal_local_subspaces import replay_error
    from modal_round4_features import backend_identity, eig_fit
    from modal_round7_common import pca_fit
    from modal_round7_nn import pca_maps
    from modal_streaming_moments import merge_moments

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    cfg = payload["contract"]
    model = setup(payload).requires_grad_(False)
    backend = backend_identity()
    toy = torch.tensor([[2, 0, 0], [-2, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 0.01], [0, 0, -0.01]],
                       device="cuda", dtype=torch.float64)
    _, _, _, fixture = eig_fit(merge_moments(None, toy))
    if fixture["rank"] != 2:
        raise ValueError("PCA fixture rank differs")
    head_cfg = payload["probe_decoder"]
    rows = {}
    torch.cuda.reset_peak_memory_stats()
    for cat in cfg["categories"]:
        fitted, reference = pca_fit(cat, payload, backend)
        probe = reference["probes"][0]
        entry = next(r for r in payload["manifests"][cat]["entries"] if r["id"] == probe["id"])
        path = Path(payload["data_root"]) / cat / "data" / probe["id"]
        if entry["label"] or hash_file(path) != entry["sha256"]:
            raise ValueError("probe must be unchanged normal")
        image = load_image(path)
        full, grid, native, padded, late = native_groups(model, image, cfg["teacher_layers"], anchor=True)
        pc = pca_maps(late, fitted, grid, native, padded)
        source = Path("/results" + payload["pca_directory"]) / cat / probe["file"]
        with np.load(source, allow_pickle=False) as z:
            anchor_errors = [replay_error(pc[i], z[f"raw{i}"]) for i in range(2)]
        early = fast_groups(model, image, cfg["teacher_layers"])
        cpu = [g.cpu() for g in full]
        cached = [g.to("cuda") for g in cpu]
        group_equal = {"early": all(torch.equal(a, b) for a, b in zip(full, early)),
                       "host_cache": all(torch.equal(a, b) for a, b in zip(full, cached))}
        torch.manual_seed(0)
        all_nets = networks(head_cfg)
        base = all_nets["pointwise"].cuda()
        del all_nets

        def update(net, optimizer, targets, seed):
            torch.manual_seed(seed)
            net.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = reconstruction_loss(targets, net(targets))
            loss.backward()
            grad = torch.cat([p.grad.detach().flatten() for p in net.parameters()])
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            return float(loss.detach()), grad

        losses, gradients, states = {}, {}, {}
        for name, targets in (("full", full), ("early", early), ("host_cache", cached)):
            net = copy.deepcopy(base)
            optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
            losses[name], gradients[name] = update(net, optimizer, targets, 123)
            states[name] = torch.cat([p.detach().flatten() for p in net.parameters()])
            del net, optimizer
        parity = {name: {"loss_absolute_error": abs(losses[name] - losses["full"]),
                         "gradient_max_abs_error": float((gradients[name] - gradients["full"]).abs().max()),
                         "update_max_abs_error": float((states[name] - states["full"]).abs().max())}
                  for name in ("early", "host_cache")}
        del gradients, states, cached, early
        teacher_times = {}
        for mode in ("full", "early"):
            times = []
            for i in range(4):
                torch.cuda.synchronize()
                started = time.perf_counter()
                targets = (native_groups(model, image, cfg["teacher_layers"])[0] if mode == "full"
                           else fast_groups(model, image, cfg["teacher_layers"]))
                torch.cuda.synchronize()
                if i:
                    times.append(time.perf_counter() - started)
                del targets
            teacher_times[mode] = times
        step_times = {}
        for mode in ("full", "host_cache"):
            net = copy.deepcopy(base)
            optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
            times = []
            for i in range(5):
                torch.cuda.synchronize()
                started = time.perf_counter()
                targets = (native_groups(model, image, cfg["teacher_layers"])[0] if mode == "full"
                           else [g.to("cuda") for g in cpu])
                _, grad = update(net, optimizer, targets, 1000 + i)
                torch.cuda.synchronize()
                if i >= 2:
                    times.append(time.perf_counter() - started)
                del targets, grad
            step_times[mode] = times
            del net, optimizer
        optimization_passed = all(group_equal.values()) and all(
            r["loss_absolute_error"] <= 1e-6 and r["gradient_max_abs_error"] <= 1e-6 and r["update_max_abs_error"] <= 1e-7
            for r in parity.values())
        rows[cat] = {"id": probe["id"], "anchor_relative_rms": anchor_errors, "group_bit_equal": group_equal,
                     "parity": parity, "teacher_seconds": teacher_times, "pointwise_full_vs_cache_step_seconds": step_times,
                     "host_cache_bytes_one_original": sum(g.numel() * g.element_size() for g in cpu),
                     "optimization_probe_passed": optimization_passed,
                     "scope": "One normal original; cache-hit microbenchmark excludes fill cost/full56-original host memory. Temporary weights discarded"}
        del full, late, fitted, pc, cpu, base, image
        torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {"status": "completed", "passed": peak <= cfg["normal_gate"]["maximum_vram_gib"],
              "categories": rows, "fixture": fixture, "backend": backend, "peak_vram_gib": peak,
              "test_images_opened": 0, "temporary_weights_discarded": True,
              "optimization_activated_in_main_pca": False}
    baseline.write_json(Path(directory) / "smoke.json", result)
    baseline.results.commit()
    return {"passed": result["passed"]}
