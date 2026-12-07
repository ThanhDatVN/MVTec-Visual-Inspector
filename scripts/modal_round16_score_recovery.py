"""Explicit CPU-only scoring recovery; frozen GPU queries and all gates retained."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
import modal_round16_scoring as scoring
from modal_eight_category_gates import evaluate
from modal_head_common import fingerprint
from modal_round14_common import attempt, read, reserve, sha
from report_round11 import closed

STUDY = "round16-score-recovery"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def score_frozen(cat, p, directory):
    parent = "/results" + p["recovery_parent"]["directory"]
    original = scoring.head_metadata

    def frozen_head(category, split, payload, _directory):
        name = "normal.json" if split == "validation" else "inference.json"
        if category in p["contract"]["categories"]:
            assert sha(Path(parent) / category / name) == p["recovery_parent"]["queries"][category][name]
        return original(category, split, payload, parent)

    scoring.head_metadata = frozen_head
    try:
        result = scoring.score(cat, "score", p, directory)
        if cat == "fabric":
            path = Path(parent) / cat / "evaluation.json"
            assert sha(path) == p["recovery_parent"]["fabric_evaluation_sha256"]
            assert result == read(path)
        return result
    finally:
        scoring.head_metadata = original


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-score", 900, hourly, lambda: score_frozen(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    import shutil

    cfg, parent = p["contract"], Path("/results" + p["recovery_parent"]["directory"])
    slots = [("controller", 7200, rates["controller"])] + [(c + "-score", 900, rates["cpu"]) for c in cfg["all_categories"]]
    reserve(p, directory, slots)
    status, calls, rows = {"status": "running", "phase": "frozen_barriers"}, {}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    try:
        for rel, digest in p["recovery_parent"]["barriers"].items():
            assert sha(parent / rel) == digest and read(parent / rel)["passed"]
            target = Path(directory) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / rel, target)
        persist()
        status["phase"] = "score"
        cats = cfg["all_categories"]
        for start in range(0, len(cats), 2):
            jobs = {c: worker.spawn(c, p, directory, rates["cpu"]) for c in cats[start:start + 2]}
            calls.update({c + "-score": job.object_id for c, job in jobs.items()})
            persist()
            errors = []
            for cat, job in jobs.items():
                try:
                    rows[cat] = job.get()
                except Exception as exc:
                    errors.append(cat + ":" + type(exc).__name__ + ":" + str(exc)[:700])
            baseline.results.reload()
            if errors:
                raise RuntimeError("; ".join(errors))
        verdict = evaluate(rows, cfg, operational_passed=True)
        result = {"categories": rows, **verdict, "public_role": "Reused development; no holdout claim",
                  "private_submission": False, "production_promotion": False, "gpu_inference_repeated": False,
                  "failed_parent_preserved": True, "fabric_evaluation_replayed_exactly": True}
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    persist()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    old, p = closed("round16-eight-screen")
    assert old["receipt"]["root_call"]["status"] == "failed" and old["result"] is None
    cfg = read(baseline.REPO / "configs/experiments/modal/round16-score-recovery-v1.json")
    parent = ROOT / "round16-eight-screen"
    normal = {c: read(parent / c / "normal.json") for c in cfg["categories"]}
    public = {c: read(parent / c / "inference.json") for c in cfg["categories"]}
    assert all(r["passed"] for r in normal.values())
    assert all(public[c]["weights_sha256"] == normal[c]["weights_sha256"] for c in cfg["categories"])
    assert all(public[c]["optimizer_steps"] == 0 for c in cfg["categories"])
    launch = read(parent / "launch.json")
    barriers = [c + "/calibration.json" for c in cfg["all_categories"]] + [c + "/replay.json" for c in cfg["known_categories"]]
    p.update(contract=cfg, recovery_parent={"directory": launch["remote_directory"],
             "barriers": {n: sha(parent / n) for n in barriers},
             "queries": {c: {n: sha(parent / c / n) for n in ("normal.json", "inference.json")} for c in cfg["categories"]},
             "fabric_evaluation_sha256": sha(parent / "fabric/evaluation.json"),
             "unresolved_started_reservations_preserved": old["unresolved_started_reservations"]})
    p["sources"]["modal_round16_score_recovery.py"] = sha(baseline.REPO / "scripts/modal_round16_score_recovery.py")
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (8 * 930 * rates["cpu"] + 7230 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round16-score-recovery-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
