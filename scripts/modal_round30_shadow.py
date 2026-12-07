"""All-public restored-model inference under measured, preregistered per-category limits."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_full_shadow_query import compute
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-round30-public-shadow", image=baseline.image)


@app.function(gpu="A10", cpu=4, memory=32768, timeout=3600, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def classic_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-shadow", p["contract"]["seconds"][cat], hourly, lambda: compute(cat, p, directory))


@app.function(gpu="H100", cpu=4, memory=65536, timeout=3600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HUB_OFFLINE": "1"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def mining_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-shadow", p["contract"]["seconds"][cat], hourly, lambda: compute(cat, p, directory))


@app.function(gpu="A100-80GB", cpu=4, memory=65536, timeout=3600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HUB_OFFLINE": "1"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def pca_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-shadow", p["contract"]["seconds"][cat], hourly, lambda: compute(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cfg = p["contract"]
    seconds = cfg["controller_seconds"]
    slots = [("controller", seconds, rates["controller"])] + [(c + "-shadow", cfg["seconds"][c], rates["gpu"]) for c in cfg["categories"]]
    control = DurableControl(directory, policy=p["identity"], seconds=seconds,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "public_shadow"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        fn = {"classic": classic_worker, "pca": pca_worker, "mining": mining_worker}[cfg["lane"]]
        rows = control.run(cfg["categories"], key=lambda c: c + "-shadow",
                           spawn=lambda c: fn.with_options(timeout=cfg["seconds"][c]).spawn(c, p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=max(cfg["seconds"].values()), width=2, after_batch=persist)
        assert all(r["passed"] for r in rows.values())
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": {c: rows[c + "-shadow"] for c in cfg["categories"]},
                            "images": sum(r["images"] for r in rows.values()), "private_rgb_opened": 0,
                            "model_identity": p["model_identity"], "combined_map_quality_evaluated": False})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(lane: str):
    assert lane in ("classic", "pca", "mining")
    name = "configs/experiments/modal/round30-" + lane + "-shadow-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg["lane"] == lane and cfg["phase"] == "test_public" and cfg["account"] == (5 if lane == "mining" else 2)
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(cfg["account"])
    study, parent_name = "round30-" + lane + "-shadow", "round35-" + lane + "-profile"
    profile, p = closed(parent_name)
    assert profile["result"]["passed"] and sha(ROOT / parent_name / "result.json") == cfg["profile_result_sha256"]
    p["contract"] = cfg
    p["sources"].update({n: sha(baseline.REPO / "scripts" / n) for n in ("modal_full_shadow_query.py", "modal_round30_shadow.py")})
    # Stable computation identity excludes transport, controller and timeout choices.
    selected = "hm" if lane == "mining" else lane
    artifacts = {selected: p["bundles"][selected]["index_sha256"]}
    if lane != "classic":
        artifacts["checkpoint"] = p["bundles"]["checkpoint"]["sha256"]
    p["model_identity"] = fingerprint({"lane": lane, "artifacts": artifacts, "sources": {n: p["sources"][n] for n in
                                        ("modal_full_models.py", "modal_component_models.py", "modal_split_models.py", "modal_dinov3_7b_maps.py",
                                         "modal_routing_gradient.py", "modal_context_reconstruction.py")}})
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    key = {"classic": "a10g", "pca": "a100_80gb", "mining": "h100"}[lane]
    rates = {"gpu": float(live["gpu_hour_cost_" + key]) + 4 * float(live["cpu_hour_cost"]) + (32 if lane == "classic" else 64) * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (sum(s + 30 for s in cfg["seconds"].values()) * rates["gpu"] + (cfg["controller_seconds"] + 30) * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert max(cfg["seconds"].values()) <= 3600 and cfg["controller_seconds"] <= 18000
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.with_options(timeout=cfg["controller_seconds"]).spawn(p, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned}))
