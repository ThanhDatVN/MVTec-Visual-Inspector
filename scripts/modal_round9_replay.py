"""R34a: tiny CPU-only replay/diagnosis sub-envelope before new GPU inference."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_round7_common import attempt, reserve_slots
from modal_round7_nn import preflight_compute
from modal_round9_common import make_payload
from modal_round9_score import replay as replay_compute

STUDY = "round9-replay"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round9-replay", image=baseline.image)


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def replay(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-replay", 900, hourly, lambda: replay_compute(cat, payload, directory))


@app.function(cpu=0.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    folder = Path(directory)
    reserve_slots(payload, directory, [("controller", 7200, rates["controller"]), ("preflight", 120, rates["cpu"])] +
                  [(c + "-replay", 900, rates["cpu"]) for c in payload["contract"]["categories"]])
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    try:
        job = preflight.spawn(payload, directory, rates["cpu"])
        calls["preflight"] = job.object_id
        persist()
        if not job.get()["passed"]:
            raise ValueError("preflight failed")
        baseline.results.reload()
        jobs = {c: replay.spawn(c, payload, directory, rates["cpu"]) for c in payload["contract"]["categories"]}
        calls.update({c + "-replay": j.object_id for c, j in jobs.items()})
        status["phase"] = "replay"
        persist()
        errors = []
        for cat, job in jobs.items():
            try:
                assert job.get()["passed"]
            except Exception as exc:
                errors.append(cat + ": " + str(exc)[:300])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        result = {"status": "completed", "passed": True, "evaluation_kind": "Frozen R33 public cache replay/diagnosis",
                  "new_public_predictions": 0, "public_rgb_opened": 0, "production_promotion": False}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload(["modal_round9_replay.py"], "replay")
    planned = (2010 * rates["cpu"] + 7230 * rates["controller"]) / 3600
    if planned > 0.25 or (ROOT / "launch.json").exists():
        raise ValueError("replay cap exceeded or existing launch")
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"),
                         "call_id": job.object_id, "payload": payload, "rates": rates,
                         "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": 0.25}))
