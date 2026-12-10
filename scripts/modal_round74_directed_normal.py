"""Normal-only paired nonlinear self/direct mining with the existing pointwise decoder."""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint, save_npz
from modal_round14_common import read, sha, source_gate

STUDY = "round74-directed-normal"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def reference_predictions(net, source, heads):
    """Explicit pointwise equations in the supplied dtype, including mixer statistics."""
    import torch
    import torch.nn.functional as F

    x = net.bottleneck(source)
    states = []
    for block in net.blocks:
        z = block.norm1(x)
        b, n, c = z.shape
        q, k, v = block.mix.qkv(z).reshape(b, n, 3, heads, c // heads).permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.silu(q) * torch.sigmoid(k) * v
        x = x + block.mix.out(mixed.transpose(1, 2).reshape(b, n, c))
        x = x + block.ffn(block.norm2(x))
        states.append(x)
    half = len(states)//2
    hidden = [sum(states[half:])/(len(states)-half), sum(states[:half])/half]
    return [layer(z) for layer, z in zip(net.outputs, hidden)]


def compute(p, directory):
    import numpy as np
    import psutil
    import torch
    import torch.nn.functional as F
    from modal_context_reconstruction import networks, reconstruction_loss, token_scores
    from modal_dinov3_7b_maps import setup
    from modal_full_protocol import relative_rms
    from modal_local_subspaces import to_quarter
    from modal_round7_nn import calibration
    from modal_round60_probe_core import box_for, feature_maps, perturb, supports
    from modal_routing_gradient import hard_loss

    from inspector.data.transforms import load_image

    cfg, started = p["contract"], time.perf_counter()
    lookups = {}
    for cat in cfg["categories"]:
        entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
        train = set().union(*(set(p["roles"][cat][key]) for key in ("fit", "selection", "audit")))
        assert len(train) == 64 and len(p["roles"][cat]["fit"]) == 48
        assert train == set(p["normal_ids"][cat])
        assert set(p["normal_order"][cat]).isdisjoint(train)
        for row in entries.values():
            assert row["split"] in ("train", "validation") and not row["label"] and row["mask"] is None
            assert sha(Path(cfg["data_root"]) / cat / "data" / row["id"]) == row["sha256"]
        lookups[cat] = entries
    model, forwards = setup(p), 0
    maximum_rss, output = 0., {"categories": {}, "public_rgb_opened": 0, "private_rgb_opened": 0}

    def check_time():
        if time.perf_counter()-started > cfg["worker_seconds"]-45:
            raise RuntimeError("Original normal-profile soft deadline; no automatic retry")

    def forward(image):
        nonlocal forwards, maximum_rss
        check_time()
        raw, grid = feature_maps(model, image, cfg["teacher_layers"])
        forwards += 1
        maximum_rss = max(maximum_rss, psutil.Process().memory_info().rss/2**30)
        assert maximum_rss <= cfg["normal_gate"]["host_rss_gib_max"]
        return raw, grid

    for cat in cfg["categories"]:
        folder = Path(directory) / cat
        roles, entries = p["roles"][cat], lookups[cat]
        cache, cache_records = {}, []
        for ident in p["normal_ids"][cat]:
            image = load_image(Path(cfg["data_root"]) / cat / "data" / ident)
            raw, grid = forward(image)
            cache[ident] = {key: value.cpu().clone() for key, value in raw.items()}
            cache_records.append({"id": ident, "input_sha256": entries[ident]["sha256"], "tokens": len(raw["17"]), "grid": list(grid)})
            del raw, image
        torch.manual_seed(cfg["seed"])
        base = networks(cfg["decoder"])["pointwise"].cuda()
        nets = {"self": base, "directed": copy.deepcopy(base)}
        assert all(torch.equal(v, nets["directed"].state_dict()[k]) for k, v in base.state_dict().items())
        counts = {n: sum(v.numel() for v in net.parameters()) for n, net in nets.items()}
        assert set(counts.values()) == {6838784}
        base.eval()
        with torch.no_grad():
            toy = torch.randn(1, 11, 4096, device="cuda")
            expected_toy = base([toy, toy])
            reference_toy = reference_predictions(base, toy, cfg["decoder"]["heads"])
            equation_error = max(float((a-b).abs().max()) for a, b in zip(expected_toy, reference_toy))
            assert equation_error <= 1e-6
        del toy, expected_toy, reference_toy

        def sources(item, arm):
            value = item[str(cfg["arms"][arm])].to("cuda").float()[None]
            return [value, value]

        def targets(item):
            value = item["17"].to("cuda").float()[None]
            return [value, value]

        def selection(cache=cache, nets=nets, roles=roles):
            result = {n: [] for n in nets}
            for net in nets.values():
                net.eval()
            with torch.no_grad():
                for ident in roles["selection"]:
                    target = targets(cache[ident])
                    for arm, net in nets.items():
                        result[arm].append(float(reconstruction_loss(target, net(sources(cache[ident], arm)))))
            return {n: float(np.mean(v)) for n, v in result.items()}

        initial, best, states = selection(), dict.fromkeys(nets, float("inf")), {}
        selected_steps, history, draws = {}, [], []
        optimizers = {n: torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]) for n, net in nets.items()}
        sampler = torch.Generator(device="cpu").manual_seed(cfg["seed"])
        for step in range(1, cfg["steps"]+1):
            check_time()
            if (step-1) % 48 == 0:
                order = torch.randperm(48, generator=sampler).tolist()
            ident = roles["fit"][order[(step-1) % 48]]
            draws.append({"id": ident, "dropout_seed": 10000+step})
            target = targets(cache[ident])
            lr = cfg["learning_rate"] * (step/25 if step <= 25 else .1+.9*(1+math.cos(math.pi*(step-25)/475))/2)
            losses = {}
            for arm, net in nets.items():
                torch.manual_seed(10000+step)
                net.train()
                optimizer = optimizers[arm]
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions = net(sources(cache[ident], arm))
                    loss = hard_loss(target, predictions, cfg["hard_fraction"], cfg["easy_gradient"])
                assert bool(torch.isfinite(loss))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                losses[arm] = float(loss.detach())
            if step % 100 == 0:
                current = selection()
                for arm, value in current.items():
                    if value < best[arm]:
                        best[arm], selected_steps[arm] = value, step
                        states[arm] = {k: v.detach().cpu().numpy().copy() for k, v in nets[arm].state_dict().items()}
                history.append({"step": step, "train_loss": losses, "selection_loss": current})
                baseline.write_json(folder / "training-progress.json", {"history": history})
                baseline.results.commit()
                print(f"{cat}: paired self/direct step{step}/500", flush=True)
        for arm, net in nets.items():
            net.load_state_dict({k: torch.as_tensor(v, device="cuda") for k, v in states[arm].items()})
            net.eval().requires_grad_(False)
        del optimizers, optimizer, predictions, loss, target
        weights = folder / "weights.npz"
        save_npz(weights, {arm+"/"+k: v for arm, state in states.items() for k, v in state.items()}, fingerprint({"payload": p["identity"], "category": cat}))
        audit = {arm: {"losses": [], "std_ratios": []} for arm in nets}
        with torch.no_grad():
            for ident in roles["audit"]:
                target = targets(cache[ident])
                for arm, net in nets.items():
                    pred = net(sources(cache[ident], arm))
                    audit[arm]["losses"].append(float(reconstruction_loss(target, pred)))
                    audit[arm]["std_ratios"].append([float(F.normalize(v.float(), dim=-1).std(1).mean()/F.normalize(target[0], dim=-1).std(1).mean().clamp_min(1e-12)) for v in pred])
        gate = cfg["normal_gate"]
        fit_pass = all(best[n]/initial[n] <= gate["selected_initial_loss_ratio_max"] and np.mean(audit[n]["losses"]) <= gate["audit_loss_max"]
                       and min(min(v) for v in audit[n]["std_ratios"]) >= gate["spatial_std_ratio_min"] for n in nets)
        fit = {"passed": bool(fit_pass), "initial_loss": initial, "selected_loss": best, "selected_step": selected_steps, "audit": audit,
               "explicit_pointwise_equations_fixture_max_abs_error": equation_error,
               "weights": {"path": str(weights), "bytes": weights.stat().st_size, "sha256": sha(weights)}, "parameters": counts,
               "history": history, "paired_draw_sha256": fingerprint(draws), "fit_records": cache_records,
               "initial_states_equal": True, "optimizer_steps_per_head": 500}
        baseline.write_json(folder / "fit.json", fit)
        baseline.results.commit()
        assert fit_pass, "Registered normal loss/collapse gate failed; no public queries"
        del selection, cache, states, pred, target
        torch.cuda.empty_cache()

        def scores(raw, arm, nets=nets):
            source = raw[str(cfg["arms"][arm])].float()[None]
            target = raw["17"].float()[None]
            with torch.no_grad():
                return token_scores([target, target], nets[arm]([source, source]))[0]

        maps, records, oracle_rows, diagnostic_inputs = {n: [] for n in nets}, [], [], []
        for i, ident in enumerate(p["normal_order"][cat]):
            image = load_image(Path(cfg["data_root"]) / cat / "data" / ident)
            raw, grid = forward(image)
            native, padded = [image.shape[1], image.shape[0]], [grid[0]*16, grid[1]*16]
            values = {n: scores(raw, n) for n in nets}
            if i == 0:
                repeat, _ = forward(image)
                assert all(torch.equal(raw[k], repeat[k]) for k in raw)
                del repeat
            if i < 3:
                errors, reference_errors = {}, {}
                oracle_tokens = cfg["oracle_tokens_per_original"]
                for arm, net in nets.items():
                    source, target = raw[str(cfg["arms"][arm])][:oracle_tokens].float()[None], raw["17"][:oracle_tokens].double()[None]
                    with torch.no_grad():
                        normal = net([source, source])
                        explicit = reference_predictions(net, source, cfg["decoder"]["heads"])
                        reference_errors[arm] = max(float((a-b).abs().max()) for a, b in zip(normal, explicit))
                        double = copy.deepcopy(net).double()
                        oracle = reference_predictions(double, source.double(), cfg["decoder"]["heads"])
                        expected = sum((1-F.cosine_similarity(target, v, dim=-1)).clamp_min(0) for v in oracle)[0]/2
                        errors[arm] = relative_rms(values[arm][:oracle_tokens].cpu().numpy().reshape(1, -1), expected.cpu().numpy().reshape(1, -1))
                        del double
                assert max(errors.values()) <= gate["score_float32_relative_rms_max"] and max(reference_errors.values()) <= 1e-6
                oracle_rows.append({"id": ident, "tokens": oracle_tokens, "relative_rms": errors, "explicit_f32_forward_max_abs_error": reference_errors})
                diagnostic_inputs.append((image.copy(), {k: v.cpu().clone() for k, v in raw.items()}, grid))
            row = {"id": ident, "native": native, "padded": padded, "grid": list(grid), "input_sha256": entries[ident]["sha256"]}
            quarter = {n: to_quarter(v.reshape(grid[1], grid[0]).cpu().numpy(), padded, native) for n, v in values.items()}
            path = folder / "validation" / (fingerprint(ident)[:24]+".npz")
            save_npz(path, quarter, fingerprint({"payload": p["identity"], "id": ident}))
            row.update(path=path.relative_to(directory).as_posix(), sha256=sha(path))
            records.append(row)
            for arm in nets:
                maps[arm].append(quarter[arm])
            del image, raw, values
        scales = {n: calibration(values, records) for n, values in maps.items()}
        assert all(np.isfinite(v) and v > 0 for v in scales.values())
        probes = []
        for image, before_cpu, grid in diagnostic_inputs:
            before = {k: v.to("cuda") for k, v in before_cpu.items()}
            baseline_scores = {n: scores(before, n) for n in nets}
            for size in (2, 4, 8):
                box = box_for(image.shape, tuple(cfg["synthetic_position"]), size)
                after, changed_grid = forward(perturb(image, box))
                assert changed_grid == grid
                masks = {n: torch.as_tensor(v, device="cuda") for n, v in supports(grid, box).items()}
                probes.append({"size": size, "scores": {n: {"normalized_local_increment": float((scores(after, n)-baseline_scores[n])[masks["local"]].mean()/baseline_scores[n].square().mean().sqrt().clamp_min(1e-12))} for n in nets}})
            after, _ = forward(np.clip(image.astype(np.float32)*1.05, 0, 255).astype(np.uint8))
            probes.append({"lighting": 1.05, "scores": {n: {"relative_rms_change": relative_rms(baseline_scores[n].cpu().numpy().reshape(1, -1), scores(after, n).cpu().numpy().reshape(1, -1))} for n in nets}})
        normal = {"passed": True, "fit": fit, "records": records, "scales": scales, "oracle": oracle_rows, "synthetic_diagnostics": probes,
                  "warm_feature_repeat_exact": True, "public_rgb_opened": 0, "private_rgb_opened": 0}
        baseline.write_json(folder / "normal.json", normal)
        baseline.write_json(folder / "profile.json", normal)
        baseline.results.commit()
        output["categories"][cat] = {"passed": True, "normal_metadata_sha256": sha(folder / "normal.json"), "weights": fit["weights"], "scales": scales,
                                      "normal_images": len(records), "oracle": oracle_rows, "synthetic_diagnostics": probes}
        del scores, nets, base, diagnostic_inputs, before_cpu, before, after, baseline_scores, maps
        torch.cuda.empty_cache()
    output.update(passed=True, forward_count=forwards, seconds=time.perf_counter()-started, maximum_host_rss_gib=maximum_rss,
                  peak_vram_gib=torch.cuda.max_memory_allocated()/2**30, private_eligible=False)
    assert output["peak_vram_gib"] <= cfg["normal_gate"]["vram_gib_max"]
    baseline.write_json(Path(directory) / "result.json", output)
    baseline.results.commit()
    return {"passed": True, "forward_count": forwards, "seconds": output["seconds"]}


@app.function(gpu="H100", cpu=4, memory=65536, timeout=900, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "normal", 900, hourly, lambda: compute(p, directory))


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    control = DurableControl(directory, policy=p["identity"], seconds=3600,
                             reserve=lambda: reserve(p, directory, [("controller", 3600, rates["controller"]), ("normal", 900, rates["gpu"])]),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    try:
        result = control.run(["normal"], key=str, spawn=lambda _: worker.spawn(p, directory, rates["gpu"]).object_id,
                             get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining), worker_seconds=900, width=1)["normal"]
        assert result["passed"]
        status = {"status": "completed", "phase": "normal_only", "passed": True}
    except Exception as exc:
        status = {"status": "failed", "phase": "normal_only", "error": type(exc).__name__+":"+str(exc)[:1200]}
    baseline.results.reload()
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    name = "configs/experiments/modal/round74-directed-mining-normal-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:"+name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    parent = read(ROOT / "round71-public-completion/local-candidates.json")
    addition = read(ROOT / "round73-additive-native/result.json")
    assert parent["passed"] and not parent["pilot_winner"] and not addition["eligible_pilot"]
    old = read(ROOT / "round65-normal-recovery/launch.json")["payload"]
    prepared = read(ROOT / "round3-eight/launch.json")["payload"]["prepared"]
    scoped = {}
    for cat in cfg["categories"]:
        needed = set(old["normal_ids"][cat]) | set(read(ROOT / "round68-matched-recovery/launch.json")["payload"]["legacy"]["normal_order"][cat])
        scoped[cat] = {"entries": [r for r in old["manifests"][cat]["entries"] if r["id"] in needed]}
    names = ("modal_round74_directed_normal.py", "modal_context_reconstruction.py", "modal_routing_gradient.py", "modal_dinov3_7b_maps.py",
             "modal_round60_probe_core.py", "modal_full_protocol.py", "modal_local_subspaces.py", "modal_round7_nn.py", "modal_full_common.py",
             "modal_durable_control.py", "modal_baseline.py", "modal_head_common.py", "modal_round14_common.py", "modal_round2_common.py", "ad2_e21_fusion.py")
    p = {"contract": cfg, "prepared": prepared, "roles": old["roles"], "normal_ids": old["normal_ids"], "manifests": scoped,
         "normal_order": read(ROOT / "round68-matched-recovery/launch.json")["payload"]["legacy"]["normal_order"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names}, "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         "closed_linear_family_sha256": sha(ROOT / "round71-public-completion/local-candidates.json"),
         "closed_additive_sha256": sha(ROOT / "round73-additive-native/result.json")}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross+sum(cfg[k] for k in ("budget_usd", "future_public_followup_hold_usd", "egress_hold_usd", "overhead_reserve_usd"))
    assert upper <= 30
    rates = {"gpu": float(live["gpu_hour_cost_h100"])+4*float(live["cpu_hour_cost"])+64*float(live["mem_gib_hour_cost"]),
             "controller": .125*float(live["cpu_hour_cost"])+.5*float(live["mem_gib_hour_cost"])}
    planned = (930*rates["gpu"]+3630*rates["controller"])/3600
    assert planned <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    p["identity"] = fingerprint(p)
    directory = "/results/"+STUDY+"/"+p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id, "payload": p,
                        "rates": rates, "planned_usd": planned, "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper}))
