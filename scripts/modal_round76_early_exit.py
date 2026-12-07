"""One small normal-only exactness/performance check of EVA's unused early-exit flag."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

STUDY = "round76-early-exit"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-"+STUDY, image=baseline.image)


def compute(p, directory):
    import numpy as np
    import timm
    import timm.models.eva
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_native_early_exit import feature_maps as early
    from modal_round60_probe_core import feature_maps as full

    from inspector.data.transforms import load_image

    cfg, started = p["contract"], time.perf_counter()
    assert timm.__version__ == cfg["timm_version"] and sha(timm.models.eva.__file__) == cfg["eva_module_sha256"]
    images = {}
    for row in p["normals"]:
        path = Path(cfg["data_root"]) / row["category"] / "data" / row["id"]
        assert row["split"] == "validation" and not row["label"] and row["mask"] is None and sha(path) == row["sha256"]
        images[row["category"]] = load_image(path)
    teacher = setup(p)
    assert teacher.__class__.__module__ == "timm.models.eva"
    assert inspect.signature(teacher.forward_intermediates).parameters["stop_early"].default is False
    rows, count = [], 0
    for category, image in images.items():
        record = {"category": category, "native": [image.shape[1], image.shape[0]], "modes": {}}
        for name, indices in cfg["indices"].items():
            timings = {"full": [], "early": []}
            for _ in range(cfg["repeats"]):
                assert time.perf_counter()-started < cfg["worker_seconds"]-20, "Original early-exit profile deadline"
                torch.cuda.synchronize()
                tick = time.perf_counter()
                reference, grid = full(teacher, image, indices)
                torch.cuda.synchronize()
                timings["full"].append(time.perf_counter()-tick)
                tick = time.perf_counter()
                candidate, candidate_grid = early(teacher, image, indices)
                torch.cuda.synchronize()
                timings["early"].append(time.perf_counter()-tick)
                assert grid == candidate_grid and set(reference) == set(candidate)
                assert all(torch.equal(reference[key], candidate[key]) for key in reference)
                count += 2
                del reference, candidate
            record["modes"][name] = {"exact": True, "seconds": timings, "warm_speedup": timings["full"][1]/timings["early"][1]}
        rows.append(record)
    modes = {}
    for name in cfg["indices"]:
        speedups = [r["modes"][name]["warm_speedup"] for r in rows]
        median, worst = float(np.median(speedups)), min(speedups)
        modes[name] = {"exact": True, "median_warm_speedup": median, "worst_warm_speedup": worst,
                       "runtime_gate_passed": median >= cfg["runtime_gate"]["median_warm_speedup_min"] and worst >= cfg["runtime_gate"]["worst_warm_speedup_min"]}
    result = {"passed": True, "modes": modes, "records": rows, "forward_count": count, "seconds": time.perf_counter()-started,
              "public_rgb_opened": 0, "private_rgb_opened": 0, "optimizer_steps": 0, "private_eligible": False}
    baseline.write_json(Path(directory) / "result.json", result)
    baseline.results.commit()
    return {"passed": True, "modes": modes}


@app.function(gpu="H100", cpu=4, memory=65536, timeout=180, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "normal", 180, hourly, lambda: compute(p, directory))


@app.function(cpu=.125, memory=512, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    control = DurableControl(directory, policy=p["identity"], seconds=1800,
                             reserve=lambda: reserve(p, directory, [("controller", 1800, rates["controller"]), ("normal", 180, rates["gpu"])]),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    try:
        result = control.run(["normal"], key=str, spawn=lambda _: worker.spawn(p, directory, rates["gpu"]).object_id,
                             get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining), worker_seconds=180, width=1)["normal"]
        assert result["passed"]
        status = {"status": "completed", "phase": "normal_exactness_runtime", "passed": True}
    except Exception as exc:
        status = {"status": "failed", "error": type(exc).__name__+":"+str(exc)[:1200]}
    baseline.results.reload()
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    name = "configs/experiments/modal/round76-early-exit-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:"+name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    extension = read(ROOT / "round16-normal-profile/launch.json")["payload"]
    pilot = read(ROOT / "round71-public-completion/launch.json")["payload"]["legacy"]
    normals = []
    for cat in cfg["categories"]:
        source = extension if cat in extension["normal_order"] else pilot
        ident = source["normal_order"][cat][0]
        normals.append(next(r for r in source["manifests"][cat]["entries"] if r["id"] == ident))
        normals[-1]["category"] = cat
    names = ("modal_round76_early_exit.py", "modal_native_early_exit.py", "modal_dinov3_7b_maps.py", "modal_round60_probe_core.py",
             "modal_full_common.py", "modal_durable_control.py", "modal_baseline.py", "modal_head_common.py", "modal_round14_common.py", "modal_round2_common.py")
    p = {"contract": cfg, "normals": normals, "prepared": read(ROOT / "round14-warm/result.json")["prepared"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names}, "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross+sum(cfg[k] for k in ("budget_usd", "prior_public_download_hold_usd", "future_other_hold_usd", "overhead_reserve_usd"))
    assert upper <= 30
    rates = {"gpu": float(live["gpu_hour_cost_h100"])+4*float(live["cpu_hour_cost"])+64*float(live["mem_gib_hour_cost"]),
             "controller": .125*float(live["cpu_hour_cost"])+.5*float(live["mem_gib_hour_cost"])}
    planned = (210*rates["gpu"]+1830*rates["controller"])/3600
    assert planned <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    p["identity"] = fingerprint(p)
    directory = "/results/"+STUDY+"/"+p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper}))
