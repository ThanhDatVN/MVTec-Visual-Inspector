"""Conditional replication screen with both seeds and frozen deployment seed0."""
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
from modal_round16_common import STUDIES, closed
from modal_round16_query import compute
from modal_round19_scoring import calibrate, score, verdict

STUDY = "round19-confirm-screen"
app = modal.App("mvi-" + STUDY, image=baseline.image)


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=360, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-normal", 360, hourly, lambda: compute(cat, "validation", p, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=720, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def public_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-public", 720, hourly, lambda: compute(cat, "test_public", p, directory))


@app.function(cpu=4, memory=16384, timeout=360, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def calibration_worker(p, directory, hourly):
    return attempt(p, directory, "calibrate", 360, hourly, lambda: calibrate(p, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score_worker(task, p, directory, hourly):
    cat, seed = task
    return attempt(p, directory, f"{cat}-s{seed}-score", 900, hourly, lambda: score(task, p, directory))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    cfg = p["contract"]
    cats = cfg["categories"]
    tasks = [(cat, seed) for cat in cats for seed in (1, 2)]
    slots = [("controller", 18000, rates["controller"]), ("calibrate", 360, rates["cpu"])]
    slots += [(c + "-" + mode, seconds, rates["gpu"]) for mode, seconds in (("normal", 360), ("public", 720)) for c in cats]
    slots += [(f"{c}-s{s}-score", 900, rates["cpu"]) for c, s in tasks]
    reserve(p, directory, slots)
    status, calls = {"status": "running", "phase": "normal"}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    def batch(fn, items, mode, rate):
        rows = {}
        status["phase"] = mode
        for start in range(0, len(items), 2):
            jobs = {item: fn.spawn(item, p, directory, rates[rate]) for item in items[start:start + 2]}
            calls.update({(f"{item[0]}-s{item[1]}-{mode}" if isinstance(item, tuple) else item + "-" + mode): job.object_id
                          for item, job in jobs.items()})
            persist()
            errors = []
            for item, job in jobs.items():
                try:
                    rows[item] = job.get()
                except Exception as exc:
                    errors.append(str(item) + ":" + type(exc).__name__ + ":" + str(exc)[:500])
            baseline.results.reload()
            if errors:
                raise RuntimeError("; ".join(errors))
        return rows

    try:
        assert all(r["passed"] for r in batch(normal_worker, cats, "normal", "gpu").values())
        job = calibration_worker.spawn(p, directory, rates["cpu"])
        calls["calibrate"], status["phase"] = job.object_id, "calibrate"
        persist()
        assert job.get()["passed"]
        baseline.results.reload()
        assert all(r["passed"] for r in batch(public_worker, cats, "public", "gpu").values())
        rows = batch(score_worker, tasks, "score", "cpu")
        by_seed = {str(seed): {cat: rows[cat, seed] for cat in cats} for seed in (1, 2)}
        gates = {seed: verdict(values, cfg) for seed, values in by_seed.items()}
        result = {"passed": all(g["passed"] for g in gates.values()), "seeds": by_seed, "gates": gates,
                  "deployment_seed": 0, "best_seed_or_category_switching": False,
                  "private_submission": False, "production_promotion": False, "public_role": "Reused development"}
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    persist()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    _, p = closed("round19-paired-fit")
    _, reference = closed("round18-complement-screen")
    cfg = read(baseline.REPO / "configs/experiments/modal/round19-confirm-screen-v1.json")
    parent = STUDIES / "round19-paired-fit"
    ref = STUDIES / "round18-complement-screen"
    p.update(contract=cfg, all_categories=cfg["categories"], known_categories=[],
             expected_controls={c: reference["parent"]["metrics"][c] for c in cfg["categories"]},
             reference_transfer=reference["reference_transfer"],
             trained_parent={"directory": read(parent / "launch.json")["remote_directory"],
                             "sha256": {c: sha(parent / c / "fit-receipt.json") for c in cfg["categories"]}},
             reference_parent={"directory": read(ref / "launch.json")["remote_directory"],
                               "calibration_sha256": {c: sha(ref / c / "calibration.json") for c in cfg["categories"]}})
    for name in ("modal_round19_screen.py", "modal_round19_scoring.py", "modal_round16_query.py", "modal_round16_scoring.py", "modal_eight_category_gates.py", "modal_tail_calibration.py", "modal_pca_native_fusion.py", "modal_pca_native_fusion_report.py"):
        p["sources"][name] = sha(baseline.REPO / "scripts" / name)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "gpu": float(live["gpu_hour_cost_h100"]) + 4 * float(live["cpu_hour_cost"]) + 64 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (6840 * rates["gpu"] + 11550 * rates["cpu"] + 18030 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (STUDIES / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round19-confirm-screen-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(STUDIES / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
