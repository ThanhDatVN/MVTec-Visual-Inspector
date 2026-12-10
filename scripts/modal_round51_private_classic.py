"""Qualified fixed classic full inference on the additional owned A10 workspace."""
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
from modal_stage_audit import closed

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round51-proxy-private"
app = modal.App("mvi-" + STUDY, image=baseline.image)


@app.function(gpu="A10", cpu=4, memory=32768, timeout=7200, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=4, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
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
    status = {"status": "running", "phase": "frozen_private_classic"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    try:
        rows = control.run(cfg["categories"], key=lambda c: c + "-private",
                           spawn=lambda c: worker.with_options(timeout=cfg["seconds"][c]).spawn(c, p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=max(cfg["seconds"].values()) + cfg.get("queue_allowance_seconds", 0),
                           width=cfg.get("max_inflight", 2), after_batch=persist)
        assert all(r["passed"] for r in rows.values()) and sum(r["images"] for r in rows.values()) == 4090
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": rows, "images": 4090,
                            "model_identity": p["model_identity"], "private_gt_opened": 0, "private_quality_evaluated": False})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(account: int = 4):
    assert account in (3, 4) and os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    name = "configs/experiments/modal/round51-proxy-private-v" + ("2" if account == 4 else "1") + ".json"
    cfg = read(baseline.REPO / name)
    quality_path = ROOT / "full-deployment-public-quality.json"
    quality = read(quality_path)
    assert quality["passed"] and sha(quality_path) == cfg["public_quality_sha256"]
    assert quality["deployment_seed"] == 0 and quality["selected_recipe"] == {"operation": "sum", "tail_clip": 10}
    assert all(sha(baseline.REPO / "scripts" / n) == digest for n, digest in quality["source_sha256"].items())
    public, p = closed("round48-proxy-public")
    port, pp = closed("round54-classic-owner-portability" if account == 4 else "round49-classic-owner-portability")
    assets, ap = closed("round57-classic-account4" if account == 4 else "round46-classic-account3")
    assert public["result"]["passed"] and port["result"]["passed"] and assets["result"]["passed"]
    assert p["model_identity"] == pp["model_identity"] == quality["model_identities"]["base"]
    p.update(contract=cfg, bundles=assets["result"]["bundles"], records=ap["records"], data_root=assets["result"]["data_root"],
             private_permit={"passed": True, "public_quality_sha256": cfg["public_quality_sha256"], "target_owner_portability_passed": True})
    p["sources"]["modal_round51_private_classic.py"] = sha(__file__)
    p["sources"]["modal_stage_audit.py"] = sha(baseline.REPO / "scripts/modal_stage_audit.py")
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + .2 + .4 + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"gpu": float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (sum(s + 30 for s in cfg["seconds"].values()) * rates["gpu"] + (cfg["controller_seconds"] + 30) * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.with_options(timeout=cfg["controller_seconds"]).spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "future_cpu_hold_usd": .2,
                                         "egress_hold_usd": .4, "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
