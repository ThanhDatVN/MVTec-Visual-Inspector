"""CPU complement test after the all-six mining objective passed but fusion failed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_composition_family import score, select
from modal_head_common import fingerprint
from modal_round14_common import attempt, read, reserve, sha
from report_round11 import closed

STUDY = "round21-composition-family"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-score", 900, hourly, lambda: score(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    import shutil

    slots = [("controller", 10800, rates["controller"])]
    slots += [(c + "-score", 900, rates["cpu"]) for c in p["contract"]["categories"]]
    reserve(p, directory, slots)
    status, calls, rows = {"status": "running", "phase": "frozen_calibration"}, {}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    try:
        parent = Path("/results" + p["family_parent"]["directory"])
        assert sha(parent / "result.json") == p["family_parent"]["result_sha256"]
        for cat, digest in p["family_parent"]["calibration_sha256"].items():
            source = parent / cat / "calibration.json"
            assert sha(source) == digest and read(source)["passed"]
            target = Path(directory) / cat / "calibration.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        persist()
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
        result = {"categories": rows, **select(rows, p["contract"], validated_max3=p["family_parent"]["validated_max3"]), "gpu_inference_repeated": False,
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
    stage, p = closed("round18-complement-screen")
    assert not stage["unresolved_started_reservations"] and stage["result"] is not None
    cfg = read(baseline.REPO / "configs/experiments/modal/round21-composition-family-v1.json")
    parent = ROOT / "round18-complement-screen"
    p.update(contract=cfg, family_parent={"directory": read(parent / "launch.json")["remote_directory"],
             "result_sha256": sha(parent / "result.json"), "validated_max3": stage["result"]["passed"],
             "calibration_sha256": {c: sha(parent / c / "calibration.json") for c in cfg["categories"]},
             "max3_metrics": {c: r["aupro_005"]["complement_f16"] for c, r in stage["result"]["categories"].items()}})
    for n in ("modal_round21_family.py", "modal_composition_family.py"):
        p["sources"][n] = sha(baseline.REPO / "scripts" / n)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    fit = ROOT / "round19-paired-fit"
    fit_hold = read(fit / "launch.json")["payload"]["contract"]["budget_usd"] if (fit / "launch.json").exists() and not (fit / "closeout.json").exists() else 0
    assert fit_hold in (0, 4.5)
    assert gross + fit_hold + cfg["budget_usd"] + cfg["future_seed_screen_cap_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    active = [a for a in apps if a["description"].startswith("mvi-") and int(a["tasks"])]
    assert all(a["description"] == "mvi-round19-paired-fit" for a in active)
    assert not active or fit_hold == 4.5
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (7440 * rates["cpu"] + 10830 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round21-composition-family-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "overlapping_fit_cap_usd": fit_hold, "future_screen_cap_usd": 10, "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
