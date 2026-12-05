"""R53: frozen full-coverage screen after paired fit, with global replay barriers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_eight_category_gates import evaluate
from modal_head_common import fingerprint
from modal_round14_common import attempt, read, reserve, sha
from modal_round16_common import STUDIES, closed
from modal_round16_query import compute
from modal_round16_scoring import calibrate, score

STUDY = "round16-eight-screen"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def make_payload():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    _, p = closed("round16-paired-fit")
    bridge, _ = closed("round16-reference-bridge-recovery")
    closed("round14-seed-screen")
    cfg = read(baseline.REPO / "configs/experiments/modal/round16-eight-screen-v1.json")
    assert cfg["budget_usd"] == 9.25
    parent = STUDIES / "round16-paired-fit"
    fit_launch = read(parent / "launch.json")
    known = STUDIES / "round14-seed-screen"
    old = read(STUDIES / "round3-eight/launch.json")["payload"]
    for cat in cfg["known_categories"]:
        ids = set(old["normal_ids"][cat])
        p["manifests"][cat] = {"entries": [r for r in old["manifests"][cat]["entries"] if r["split"] != "train" or r["id"] in ids]}
    p.update(contract=cfg, all_categories=cfg["all_categories"], known_categories=cfg["known_categories"],
             reference_transfer=bridge["result"], known_data_root="/data/round14-seed",
             trained_parent={"directory": fit_launch["remote_directory"], "sha256": {c: sha(parent / c / "fit-receipt.json") for c in cfg["categories"]}},
             known_heads={"directory": read(known / "launch.json")["remote_directory"],
                          "sha256": {c: {n: sha(known / c / n) for n in ("normal.json", "inference.json")} for c in cfg["known_categories"]}},
             known_tail={c: read(STUDIES / "round15-tail-calibration" / c / "normal.json") for c in cfg["known_categories"]},
             known_candidate={c: read(STUDIES / "round15-tail-calibration/result.json")["categories"][c]["aupro_005"]["mining_tail"] for c in cfg["known_categories"]})
    for n in ("modal_round16_screen.py", "modal_round16_query.py", "modal_round16_scoring.py", "modal_eight_category_gates.py", "modal_tail_calibration.py", "modal_pca_native_fusion.py", "modal_pca_native_fusion_report.py"):
        p["sources"][n] = sha(baseline.REPO / "scripts" / n)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + 9.25 + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "gpu": float(live["gpu_hour_cost_h100"]) + 4 * float(live["cpu_hour_cost"]) + 64 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    return p, rates, {"gross_before_usd": gross, "new_cap_usd": 9.25, "reserve_usd": 2, "main_cap_usd": 25}


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=300, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-normal", 300, hourly, lambda: compute(cat, "validation", p, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=630, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def public_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-public", 630, hourly, lambda: compute(cat, "test_public", p, directory))


@app.function(cpu=4, memory=16384, timeout=360, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def calibration_worker(p, directory, hourly):
    return attempt(p, directory, "calibrate", 360, hourly, lambda: calibrate(p, directory))


@app.function(cpu=4, memory=16384, timeout=400, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def replay_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-replay", 400, hourly, lambda: score(cat, "replay", p, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-score", 900, hourly, lambda: score(cat, "score", p, directory))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    cfg = p["contract"]
    slots = [("controller", 18000, rates["controller"]), ("calibrate", 360, rates["cpu"])]
    for mode, seconds, cats, rate in (("normal", 300, cfg["categories"], "gpu"), ("public", 630, cfg["categories"], "gpu"),
                                      ("replay", 400, cfg["known_categories"], "cpu"), ("score", 900, cfg["all_categories"], "cpu")):
        slots += [(c + "-" + mode, seconds, rates[rate]) for c in cats]
    reserve(p, directory, slots)
    folder = Path(directory)
    status, calls = {"status": "running", "phase": "normal"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    def batch(fn, cats, mode, rate):
        rows = {}
        status["phase"] = mode
        for start in range(0, len(cats), 2):
            jobs = {c: fn.spawn(c, p, directory, rates[rate]) for c in cats[start:start + 2]}
            calls.update({c + "-" + mode: j.object_id for c, j in jobs.items()})
            persist()
            errors = []
            for cat, job in jobs.items():
                try:
                    rows[cat] = job.get()
                except Exception as exc:
                    errors.append(cat + ":" + str(exc)[:400])
            baseline.results.reload()
            if errors:
                raise RuntimeError("; ".join(errors))
            assert all(r["passed"] for r in rows.values())
        return rows

    try:
        batch(normal_worker, cfg["categories"], "normal", "gpu")
        job = calibration_worker.spawn(p, directory, rates["cpu"])
        calls["calibrate"], status["phase"] = job.object_id, "calibrate"
        persist()
        assert job.get()["passed"]
        baseline.results.reload()
        batch(replay_worker, cfg["known_categories"], "replay", "cpu")
        batch(public_worker, cfg["categories"], "public", "gpu")
        rows = batch(score_worker, cfg["all_categories"], "score", "cpu")
        verdict = evaluate(rows, cfg, operational_passed=True)
        result = {"status": "completed", "categories": rows, **verdict, "production_promotion": False, "private_submission": False,
                  "public_role": "Reused development, 2 known plus6 extension categories; no untouched holdout claim"}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1600])
    persist()
    return status


@app.local_entrypoint()
def main():
    p, rates, audit = make_payload()
    planned = (5940 * rates["gpu"] + 8690 * rates["cpu"] + 18030 * rates["controller"]) / 3600
    assert planned <= 9.25 and not (STUDIES / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round16-eight-screen-v1.json"
    assert p["contract"] == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(STUDIES / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
