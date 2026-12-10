"""R40: normal-only full-cache and four-head numerical/profile gate."""
from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_round7_common import attempt, reserve_slots
from modal_round11_common import preflight_compute
from modal_round13_cache import profile
from modal_round13_common import make_payload

STUDY = "round13-cache-smoke"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=300, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-profile", 300, hourly, lambda: profile(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    slots = [("controller", 3600, rates["controller"]), ("preflight", 120, rates["cpu"])]
    slots += [(c + "-profile", 300, rates["gpu"]) for c in payload["contract"]["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    try:
        job = preflight.spawn(payload, directory, rates["cpu"])
        calls["preflight"] = job.object_id
        persist()
        if not job.get()["passed"]:
            raise ValueError("preflight failed")
        baseline.results.reload()
        status["phase"] = "profile"
        jobs = {c: worker.spawn(c, payload, directory, rates["gpu"]) for c in payload["contract"]["categories"]}
        calls.update({c + "-profile": j.object_id for c, j in jobs.items()})
        persist()
        rows, errors = {}, []
        for cat, job in jobs.items():
            try:
                rows[cat] = job.get()
            except Exception as exc:
                errors.append(cat + ": " + str(exc)[:400])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        passed = all(r["passed"] for r in rows.values())
        baseline.write_json(Path(directory) / "result.json", {"passed": passed, "categories": rows, "public_evaluated": False, "production_promotion": False})
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload(STUDY, ["modal_round13_smoke.py"], 1.)
    planned = (660 * rates["gpu"] + 150 * rates["cpu"] + 3630 * rates["controller"]) / 3600
    assert planned <= 1 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": 1}))
