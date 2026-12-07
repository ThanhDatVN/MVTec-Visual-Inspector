"""Qualification/public replay of the frozen combined loader; separated-process failure stays rejected."""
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
from modal_proxy_classic_query import compute
from modal_round14_common import read, sha, source_gate
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-round47-proxy-classic", image=baseline.image)


@app.function(gpu="A10", cpu=4, memory=32768, timeout=3600, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-query", p["contract"]["seconds"][cat], hourly, lambda: compute(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cfg = p["contract"]
    slots = [("controller", cfg["controller_seconds"], rates["controller"])]
    slots += [(c + "-query", cfg["seconds"][c], rates["gpu"]) for c in cfg["categories"]]
    control = DurableControl(directory, policy=p["identity"], seconds=cfg["controller_seconds"],
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": cfg["phase"]}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        rows = control.run(cfg["categories"], key=lambda c: c + "-query",
                           spawn=lambda c: worker.with_options(timeout=cfg["seconds"][c]).spawn(c, p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=max(cfg["seconds"].values()), width=2, after_batch=persist)
        assert all(r["passed"] for r in rows.values())
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": rows, "images": sum(r["images"] for r in rows.values()),
                            "model_identity": p["model_identity"], "private_gt_opened": 0, "joint_quality_still_required": True})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(phase: str = "validation"):
    assert phase in ("validation", "test_public") and os.environ.get("MVI_MODAL_ACCOUNT") == "2"
    study = "round47-proxy-normal" if phase == "validation" else "round48-proxy-public"
    name = "configs/experiments/modal/" + study + "-v1.json"
    cfg = read(baseline.REPO / name)
    if phase == "test_public":
        profile, _ = closed("round47-proxy-normal")
        assert profile["result"]["passed"]
    _, p = closed("round35-classic-profile")
    p["contract"] = cfg
    p["sources"].update({n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round47_proxy_classic.py", "modal_proxy_classic_query.py", "modal_deployment_equivalence.py")})
    p["model_identity"] = fingerprint({"bundle": p["bundles"]["classic"]["index_sha256"],
                                      "model_sources": {n: p["sources"][n] for n in ("modal_component_models.py", "modal_full_models.py", "modal_proxy_classic_query.py")}})
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"gpu": float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (sum(s + 30 for s in cfg["seconds"].values()) * rates["gpu"] + (cfg["controller_seconds"] + 30) * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.with_options(timeout=cfg["controller_seconds"]).spawn(p, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned}))
