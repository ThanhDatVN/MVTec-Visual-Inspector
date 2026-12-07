"""CPU complement test after the all-six mining objective passed but fusion failed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round14_common import attempt, read, reserve, sha
from modal_round18_complement import calibrate, score, verdict
from report_round11 import closed

STUDY = "round18-complement-screen"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def normal_worker(p, directory, hourly):
    return attempt(p, directory, "normal", 600, hourly, lambda: calibrate(p, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-score", 900, hourly, lambda: score(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    slots = [("controller", 10800, rates["controller"]), ("normal", 600, rates["cpu"])]
    slots += [(c + "-score", 900, rates["cpu"]) for c in p["contract"]["categories"]]
    reserve(p, directory, slots)
    status, calls, rows = {"status": "running", "phase": "normal"}, {}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    try:
        job = normal_worker.spawn(p, directory, rates["cpu"])
        calls["normal"] = job.object_id
        persist()
        assert job.get()["passed"]
        baseline.results.reload()
        status["phase"] = "score"
        cats = p["contract"]["categories"]
        for start in range(0, len(cats), 2):
            jobs = {c: score_worker.spawn(c, p, directory, rates["cpu"]) for c in cats[start:start + 2]}
            calls.update({c + "-score": job.object_id for c, job in jobs.items()})
            persist()
            errors = []
            for cat, job in jobs.items():
                try:
                    rows[cat] = job.get()
                except Exception as exc:
                    errors.append(cat + ":" + type(exc).__name__ + ":" + str(exc)[:800])
            baseline.results.reload()
            if errors:
                raise RuntimeError("; ".join(errors))
        result = {"categories": rows, **verdict(rows, p["contract"]), "gpu_inference_repeated": False,
                  "mask_changes": False, "private_submission": False, "production_promotion": False,
                  "public_role": "Reused development; new hypothesis after R54, not independent confirmation"}
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    persist()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    stage, p = closed("round16-score-recovery")
    assert not stage["unresolved_started_reservations"] and not stage["result"]["passed"]
    assert stage["result"]["gates"]["extension_objective"]["passes_fusion_pilot"]
    cfg = read(baseline.REPO / "configs/experiments/modal/round18-complement-screen-v1.json")
    parent = ROOT / "round16-score-recovery"
    p.update(contract=cfg, query_directory=p["recovery_parent"]["directory"],
             parent={"directory": read(parent / "launch.json")["remote_directory"],
                     "result_sha256": sha(parent / "result.json"),
                     "calibration_sha256": {c: sha(parent / c / "calibration.json") for c in cfg["categories"]},
                     "metrics": {c: r["aupro_005"] for c, r in stage["result"]["categories"].items()}})
    for n in ("modal_round18_screen.py", "modal_round18_complement.py"):
        p["sources"][n] = sha(baseline.REPO / "scripts" / n)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (8070 * rates["cpu"] + 10830 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round18-complement-screen-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
