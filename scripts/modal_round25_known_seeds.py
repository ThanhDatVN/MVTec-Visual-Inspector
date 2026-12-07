"""No-GPU completion of seed1/2 coverage for sheet_metal and wallplugs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_head_common import fingerprint
from modal_round14_common import attempt, read, reserve, sha, source_gate
from report_round11 import closed

STUDY = "round25-known-seeds"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def prepare(p, directory):
    import numpy as np
    from modal_round16_scoring import array
    from modal_round19_scoring import calibrate
    from modal_tail_calibration import normal_tail

    source = Path("/results" + p["known_query"]["directory"])
    for cat in p["all_categories"]:
        for name in ("normal.json", "inference.json"):
            path = source / cat / name
            assert sha(path) == p["known_query"]["sha256"][cat][name]
            data = read(path)
            if name == "normal.json":
                fields = [f"mean_{m}_s{s}" for s in (1, 2) for m in ("std", "hm")]
                data["p95"] = {n: data["p95"][n] for n in fields}
                data["tails"] = {n: normal_tail(data["records"], lambda row, n=n, data=data: (array(source, row, n) / data["p95"][n]).astype(np.float32)) for n in fields}
                assert data["passed"]
            baseline.write_json(Path(directory) / cat / name, data)
    baseline.results.commit()
    return calibrate(p, directory)


def cached_score(task, p, directory):
    import modal_round16_scoring as arrays
    from modal_round19_scoring import score

    original = arrays.array

    def redirected(root, row, field):
        if Path(root) == Path(directory):
            root = Path("/results" + p["known_query"]["directory"])
        return original(root, row, field)

    arrays.array = redirected
    try:
        result = score(task, p, directory)
        cat, seed = task
        errors = {m: {s: abs(result["aupro_005"][m][s] - p["known_query"]["metrics"][cat][f"mean_{m}_s{seed}"][s])
                      for s in ("all", "regular", "shift")} for m in ("std", "hm")}
        assert max(v for r in errors.values() for v in r.values()) <= 1e-10
        result["historical_head_absolute_errors"] = errors
        baseline.write_json(Path(directory) / ("seed" + str(seed)) / cat / "evaluation.json", result)
        baseline.results.commit()
        return result
    finally:
        arrays.array = original


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def normal_worker(p, directory, hourly):
    return attempt(p, directory, "normal", 300, hourly, lambda: prepare(p, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score_worker(task, p, directory, hourly):
    cat, seed = task
    return attempt(p, directory, f"{cat}-s{seed}-score", 900, hourly, lambda: cached_score(task, p, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    tasks = [(c, s) for c in p["all_categories"] for s in (1, 2)]
    slots = [("controller", 7200, rates["controller"]), ("normal", 300, rates["cpu"])]
    slots += [(f"{c}-s{s}-score", 900, rates["cpu"]) for c, s in tasks]
    control = DurableControl(directory, policy=p["identity"], seconds=7200, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "normal"}

    def progress():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    def get(call, remaining):
        result = modal.FunctionCall.from_id(call).get(timeout=remaining)
        assert result["passed"]
        return result

    try:
        control.run(["normal"], key=str, spawn=lambda _: normal_worker.spawn(p, directory, rates["cpu"]).object_id,
                    get=get, worker_seconds=300, width=1, after_batch=progress)
        status["phase"] = "score"
        progress()
        rows = control.run(tasks, key=lambda t: f"{t[0]}-s{t[1]}-score",
                           spawn=lambda t: score_worker.spawn(t, p, directory, rates["cpu"]).object_id,
                           get=get, worker_seconds=900, width=2, after_batch=progress)
        seeds = {str(s): {c: rows[f"{c}-s{s}-score"] for c in p["all_categories"]} for s in (1, 2)}
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "seeds": seeds,
                            "quality_evaluated": False, "aggregation_required_with_round19": True,
                            "new_gpu_inference": False, "mask_changes": False, "private_submission": False})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    progress()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    family, p = closed("round21-composition-family")
    legacy, _ = closed("round14-seed-screen")
    assert family["result"]["selected_recipe"] == {"operation": "sum", "tail_clip": 10}
    cfg = read(baseline.REPO / "configs/experiments/modal/round25-known-seeds-v1.json")
    source, ref = ROOT / "round14-seed-screen", ROOT / "round18-complement-screen"
    p.update(contract=cfg, all_categories=cfg["categories"], known_categories=[], data_root=p["known_data_root"],
             selected_recipe=cfg["required_recipe"],
             expected_controls={c: p["parent"]["metrics"][c] for c in cfg["categories"]},
             reference_parent={"directory": read(ref / "launch.json")["remote_directory"], "calibration_sha256": {c: sha(ref / c / "calibration.json") for c in cfg["categories"]}},
             known_query={"directory": read(source / "launch.json")["remote_directory"],
                          "sha256": {c: {n: sha(source / c / n) for n in ("normal.json", "inference.json")} for c in cfg["categories"]},
                          "metrics": {c: legacy["result"]["categories"][c]["aupro_005"] for c in cfg["categories"]}})
    for n in ("modal_round25_known_seeds.py", "modal_round19_scoring.py", "modal_durable_control.py"):
        p["sources"][n] = sha(baseline.REPO / "scripts" / n)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    confirm = ROOT / "round19-confirm-screen"
    hold = 10 if (confirm / "launch.json").exists() and not (confirm / "closeout.json").exists() else 0
    assert gross + hold + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(a["description"] == "mvi-round19-confirm-screen" for a in apps if a["description"].startswith("mvi-") and int(a["tasks"]))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (4050 * rates["cpu"] + 7230 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round25-known-seeds-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "overlapping_confirmation_cap_usd": hold,
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
