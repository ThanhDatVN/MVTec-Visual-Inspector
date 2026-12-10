"""Require exact raw/B/mask replay after restoring R20 native CNN arithmetic."""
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
from modal_round14_common import read, sha, source_gate
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round33-component-context"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def diagnose(p, directory):
    import modal_full_models as models
    from modal_component_models import classic_models
    from modal_round32_diagnostic import diagnose as original_diagnose

    models.classic_models = classic_models
    result = original_diagnose(p, directory)
    baseline.write_json(Path(directory) / "diagnostic.json", result)
    baseline.results.commit()
    assert all(v["float16_bit_equal"] for r in result["records"] for v in r["components"].values())
    assert all(r["old_raw_reconstructed_base_relative_rms"] == r["new_raw_reconstructed_base_relative_rms"] ==
               r["direct_wrapper_vs_reconstruction_relative_rms"] == 0 for r in result["records"])
    assert all(r.get("old_raw_mask_unequal_pixels", 0) == r.get("restored_mask_unequal_pixels", 0) ==
               r["direct_mask_vs_reconstructed_unequal_pixels"] == 0 for r in result["records"])
    result.update(operational_only=False, raw_component_gate_passed=True, old_failed_profile_preserved=True,
                  private_execution_eligible=False, all_eight_normal_profile_still_required=True)
    return result


@app.function(gpu="A10", cpu=4, memory=32768, timeout=360, volumes=baseline.mounts,
              env={"HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "diagnose", 360, hourly, lambda: diagnose(p, directory))


@app.function(cpu=.125, memory=512, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    slots = [("controller", 1800, rates["controller"]), ("diagnose", 360, rates["gpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=1800, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "exact_context_replay"}
    try:
        rows = control.run(["diagnose"], key=str, spawn=lambda _: worker.spawn(p, directory, rates["gpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining), worker_seconds=360, width=1)
        baseline.results.reload()
        assert rows["diagnose"]["passed"]
        baseline.write_json(Path(directory) / "result.json", rows["diagnose"])
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1000])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "2"
    previous, p = closed("round32-component-diagnostic")
    assert previous["result"]["passed"] and previous["result"]["operational_only"]
    name = "configs/experiments/modal/round33-component-context-v1.json"
    cfg = read(baseline.REPO / name)
    p["contract"] = cfg
    for n in ("modal_round33_context.py", "modal_component_models.py"):
        p["sources"][n] = sha(baseline.REPO / "scripts" / n)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"gpu": float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (390 * rates["gpu"] + 1830 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
