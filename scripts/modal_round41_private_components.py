"""Measured, bounded original-backend private component caching after its public gate."""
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
from modal_head_common import fingerprint
from modal_private_component_query import compute
from modal_round14_common import read, sha, source_gate
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-round41-private-components", image=baseline.image)


@app.function(gpu="H100", cpu=4, memory=65536, timeout=7200, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HUB_OFFLINE": "1"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def mining_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-private", p["contract"]["seconds"][cat], hourly, lambda: compute(cat, p, directory))


@app.function(gpu="A100-80GB", cpu=4, memory=65536, timeout=7200, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HUB_OFFLINE": "1"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def pca_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-private", p["contract"]["seconds"][cat], hourly, lambda: compute(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=36000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cfg = p["contract"]
    slots = [("controller", cfg["controller_seconds"], rates["controller"])]
    slots += [(c + "-private", cfg["seconds"][c], rates["gpu"]) for c in cfg["categories"]]
    control = DurableControl(directory, policy=p["identity"], seconds=cfg["controller_seconds"],
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "frozen_private_components"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        fn = mining_worker if cfg["lane"] == "mining" else pca_worker
        rows = control.run(cfg["categories"], key=lambda c: c + "-private",
                           spawn=lambda c: fn.with_options(timeout=cfg["seconds"][c]).spawn(c, p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=max(cfg["seconds"].values()), width=2, after_batch=persist)
        assert all(r["passed"] for r in rows.values()) and sum(r["images"] for r in rows.values()) == 4090
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": {c: rows[c + "-private"] for c in cfg["categories"]},
                            "images": 4090, "private_gt_opened": 0, "private_quality_evaluated": False,
                            "fusion_export_blocked": True, "model_identity": p["model_identity"]})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(lane: str):
    assert lane in ("pca", "mining")
    name = "configs/experiments/modal/round41-" + lane + "-private-v1.json"
    cfg = read(baseline.REPO / name)
    account = 5 if lane == "mining" else 2
    assert cfg["account"] == account and os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    shadow_name = "round30-" + lane + "-shadow"
    shadow, p = closed(shadow_name)
    seeds, _ = closed("round26-seed-score-recovery")
    data_name = "round40-private-data-account" + str(account)
    data, dp = closed(data_name)
    assert shadow["result"]["passed"] and shadow["result"]["images"] == 1084 and seeds["result"]["passed"] and data["result"]["passed"]
    assert sha(ROOT / shadow_name / "result.json") == cfg["public_result_sha256"]
    p.update(contract=cfg, records=dp["records"], data_root=dp["data_root"],
             private_permit={"passed": True, "scope": "component cache only after own all-public parity and fixed seed0 recipe",
                             "fusion_export_blocked": True, "public_study": shadow_name,
                             "public_result_sha256": cfg["public_result_sha256"], "seed_confirmation": "round26-seed-score-recovery"})
    p["sources"].update({n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round41_private_components.py", "modal_private_component_query.py")})
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + cfg["future_other_hold_usd"] + cfg["egress_hold_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(a["description"] in cfg["allowed_overlap"] for a in apps if a["description"].startswith("mvi-") and int(a["tasks"]))
    rates = {"gpu": float(live["gpu_hour_cost_" + ("h100" if lane == "mining" else "a100_80gb")])
             + 4 * float(live["cpu_hour_cost"]) + 64 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (sum(s + 30 for s in cfg["seconds"].values()) * rates["gpu"] + (cfg["controller_seconds"] + 30) * rates["controller"]) / 3600
    study = "round41-" + lane + "-private"
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert max(cfg["seconds"].values()) <= 7200 and cfg["controller_seconds"] <= 36000
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.with_options(timeout=cfg["controller_seconds"]).spawn(p, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"],
                                         "future_other_hold_usd": cfg["future_other_hold_usd"], "egress_hold_usd": cfg["egress_hold_usd"],
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned}))
