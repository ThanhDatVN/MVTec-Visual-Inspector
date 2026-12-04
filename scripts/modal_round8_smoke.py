"""R32: capped native reconstruction numerical/backward/profile check on normal only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round7_common import attempt, pca_fit, reserve_slots
from modal_round7_common import make_payload as reference_payload
from modal_round7_nn import preflight_compute

STUDY = "round8-reconstruction-smoke"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round8-reconstruction-smoke", image=baseline.image)


def make_payload():
    studies = baseline.REPO / "reports/studies/modal"
    parent = studies / "round7-nn-baseline"
    old = json.loads((parent / "launch.json").read_text())
    names = sorted(set(old["payload"]["sources"]) | {"modal_context_reconstruction.py", "modal_round8_smoke.py"})
    payload, rates, audit = reference_payload(names)
    for study in ("round7-nn", "round7-nn-warm", "round7-nn-baseline"):
        final = json.loads((studies / study / "final-billing-and-apps.json").read_text())
        assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
        assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    cfg = json.loads((baseline.REPO / "configs/experiments/modal/round8-reconstruction-smoke-v1.json").read_text())
    assert cfg["budget_usd"] == 0.6 and cfg["teacher_layers"] == [9, 17, 25, 33]
    assert cfg["categories"] == payload["contract"]["categories"]
    assert audit["gross_before_usd"] + cfg["budget_usd"] + 2 <= 25
    payload["contract"] = cfg
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    audit["new_cap_usd"] = cfg["budget_usd"]
    audit["parent_closed_result_sha256"] = hashlib.sha256((parent / "result.json").read_bytes()).hexdigest()
    return payload, rates, audit


def smoke_compute(payload, directory):
    import time

    import numpy as np
    import torch
    from modal_context_reconstruction import (
        native_groups,
        networks,
        numerical_fixture,
        reconstruction_loss,
    )
    from modal_dinov3_7b_maps import setup
    from modal_local_subspaces import replay_error
    from modal_round4_features import backend_identity
    from modal_round7_nn import pca_maps

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    baseline.data.reload()
    cfg = payload["contract"]
    model = setup(payload).requires_grad_(False)
    backend = backend_identity()
    fixture = numerical_fixture(cfg["decoder"])
    rows = {}
    torch.cuda.reset_peak_memory_stats()
    for cat in cfg["categories"]:
        seed_everything(cfg["seed"])
        fitted, info = pca_fit(cat, payload, backend)
        probe = info["probes"][0]
        entry = next(r for r in payload["manifests"][cat]["entries"] if r["id"] == probe["id"])
        path = Path(payload["data_root"]) / cat / "data" / probe["id"]
        if entry["label"] or entry["split"] != "validation" or hash_file(path) != entry["sha256"]:
            raise ValueError("smoke must use the unchanged normal probe")
        image = load_image(path)
        torch.cuda.synchronize()
        started = time.perf_counter()
        groups, grid, native, padded, raw = native_groups(model, image, cfg["teacher_layers"], anchor=True)
        torch.cuda.synchronize()
        cold = time.perf_counter() - started
        pc = pca_maps(raw, fitted, grid, native, padded)
        source = Path("/results" + payload["pca_directory"]) / cat / probe["file"]
        with np.load(source, allow_pickle=False) as z:
            errors = [replay_error(pc[i], z[f"raw{i}"]) for i in range(2)]
        del pc, raw, fitted
        teacher_times, prefix_errors = [], []
        for _ in range(2):
            torch.cuda.synchronize()
            started = time.perf_counter()
            fresh, grid2, native2, padded2, _ = native_groups(model, image, cfg["teacher_layers"])
            torch.cuda.synchronize()
            teacher_times.append(time.perf_counter() - started)
            assert (grid2, native2, padded2) == (grid, native, padded)
            prefix_errors.append(max(float((a - b).norm() / a.norm()) for a, b in zip(groups, fresh)))
            del fresh
        if any(g.requires_grad for g in groups):
            raise ValueError("teacher groups must be detached")
        nets = {n: net.cuda() for n, net in networks(cfg["decoder"]).items()}
        opt = {n: torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4) for n, net in nets.items()}
        counts = {n: sum(p.numel() for p in net.parameters()) for n, net in nets.items()}
        initial_weights = {n: net.bottleneck[0].weight.detach().clone() for n, net in nets.items()}

        def measure(net, targets):
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                loss = reconstruction_loss(targets, net(targets))
            return float(loss)

        initial = {n: measure(net, groups) for n, net in nets.items()}
        paired_times, histories = [], {n: [] for n in nets}
        for step in range(6):
            torch.cuda.synchronize()
            started = time.perf_counter()
            for n, net in nets.items():
                torch.manual_seed(1000 + step)
                net.train()
                opt[n].zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = reconstruction_loss(groups, net(groups))
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite normal reconstruction loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                if float(norm) <= 0:
                    raise ValueError("zero decoder gradient")
                opt[n].step()
                histories[n].append({"step": step + 1, "loss": float(loss.detach()), "grad_norm": float(norm)})
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if step >= 3:
                paired_times.append(elapsed)
        final = {n: measure(net, groups) for n, net in nets.items()}
        updates = {n: float((net.bottleneck[0].weight.detach() - initial_weights[n]).abs().max()) for n, net in nets.items()}
        finite = all(np.isfinite(v) for v in [*initial.values(), *final.values(), *paired_times, *teacher_times])
        checks = {
            "finite": finite, "matched_parameter_counts": len(set(counts.values())) == 1,
            "teacher_frozen": not model.training and all(p.grad is None and not p.requires_grad for p in model.parameters()),
            "weights_updated": min(updates.values()) > 0,
            "normal_loss_decreased": all(final[n] < initial[n] for n in nets),
            "pca_anchor": max(errors) <= cfg["gate"]["pca_probe_relative_rms_max"],
            "partial_full_teacher_groups": max(prefix_errors) <= 1e-6,
            "head_runtime": max(paired_times) <= cfg["gate"]["maximum_paired_head_step_seconds"],
            "teacher_runtime": max(teacher_times) <= cfg["gate"]["maximum_warm_teacher_seconds"],
        }
        rows[cat] = {
            "id": probe["id"], "native": list(native), "grid": list(grid), "tokens": grid[0] * grid[1],
            "cold_full_teacher_seconds": cold, "warm_teacher_seconds": teacher_times,
            "paired_head_step_seconds": paired_times, "parameter_counts": counts,
            "initial_normal_loss": initial, "final_normal_loss": final, "optimizer_history": histories,
            "first_projection_max_weight_update": updates, "pca_probe_relative_rms": errors,
            "partial_full_teacher_group_relative_rms": prefix_errors, "checks": checks, "passed": all(checks.values()),
        }
        print(f"{cat}: reconstruction smoke passed={rows[cat]['passed']}, paired steps={paired_times}", flush=True)
        del groups, nets, opt, initial_weights, image, net
        torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {"status": "completed", "passed": all(r["passed"] for r in rows.values()) and peak <= cfg["gate"]["maximum_vram_gib"],
              "categories": rows, "backend": backend, "fixture": fixture, "peak_vram_gib": peak,
              "temporary_optimizer_steps_per_head_per_category": 6, "weights_discarded": True,
              "test_images_opened": 0, "public_evaluated": False, "production_promotion": False,
              "scope": "Engineering/numerical/gradient smoke, not heldout normal generalization or anomaly accuracy"}
    baseline.write_json(Path(directory) / "smoke.json", result)
    baseline.results.commit()
    return {"passed": result["passed"]}


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=300, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=1, scaledown_window=2, retries=0)
def smoke(payload, directory, hourly):
    return attempt(payload, directory, "smoke", 300, hourly, lambda: smoke_compute(payload, directory))


@app.function(cpu=0.125, memory=512, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    folder = Path(directory)
    reserve_slots(payload, directory, [("controller", 1800, rates["controller"]),
                                      ("preflight", 120, rates["cpu"]), ("smoke", 300, rates["gpu"])])
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    try:
        persist()
        for fn, stage, rate in ((preflight, "preflight", rates["cpu"]), (smoke, "smoke", rates["gpu"])):
            call = fn.spawn(payload, directory, rate)
            status["phase"], calls[stage] = stage, call.object_id
            persist()
            passed = call.get()["passed"]
            baseline.results.reload()
            if not passed:
                break
        result = {"status": "completed", "passed": passed, "public_evaluated": False, "production_promotion": False}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload()
    planned = (rates["controller"] * 1830 + rates["cpu"] * 150 + rates["gpu"] * 330) / 3600
    if planned > 0.6 or (ROOT / "launch.json").exists():
        raise ValueError("existing launch or smoke cap exceeded")
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"),
                         "call_id": call.object_id, "payload": payload, "rates": rates,
                         "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": call.object_id, "planned_usd": planned, "cap_usd": 0.6}))
