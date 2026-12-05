"""R45: paired seed1/2 training, normal cache and audit only."""
from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round14_common import STUDIES, attempt, closed, payload_for, read, reserve
from modal_round14_common import preflight as preflight_compute
from modal_round14_train import fit

STUDY = "round14-seed-fit"
ROOT = STUDIES / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def payload_with_profile():
    p, rates, audit = payload_for(STUDY, ["modal_round14_fit.py", "modal_round14_train.py"])
    prepared = p["prepared"]
    assert Path(prepared["checkpoint"]).parts[-5:] == ("hf", "hub", "blobs", "15", prepared["resolved_blob_name"])
    prepared["cpu_verified_internal_path"] = prepared["checkpoint"]
    prepared["checkpoint"] = "/cache/hf/hub/blobs/15/" + prepared["resolved_blob_name"]
    closed("round13-cache-smoke")
    p["profile_records"] = {c: read(STUDIES / "round13-cache-smoke" / c / "profile.json")["cache"]["records"] for c in p["contract"]["categories"]}
    assert p["contract"]["derived_timeout_seconds"] == 480 <= p["contract"]["execution"]["fit_timeout_seconds"]
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    return p, rates, audit


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-fit", 600, hourly, lambda: fit(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    reserve(payload, directory, [("controller", 10800, rates["controller"]), ("preflight", 120, rates["cpu"])] +
                  [(c + "-fit", 600, rates["gpu"]) for c in payload["contract"]["categories"]])
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    try:
        job = preflight.spawn(payload, directory, rates["cpu"])
        calls["preflight"] = job.object_id
        persist()
        assert job.get()["passed"]
        baseline.results.reload()
        status["phase"] = "fit"
        jobs = {c: worker.spawn(c, payload, directory, rates["gpu"]) for c in payload["contract"]["categories"]}
        calls.update({c + "-fit": j.object_id for c, j in jobs.items()})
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
        baseline.write_json(Path(directory) / "result.json", {"passed": passed, "categories": rows,
                            "public_evaluated": False, "production_promotion": False})
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = payload_with_profile()
    planned = (1260 * rates["gpu"] + 150 * rates["cpu"] + 10830 * rates["controller"]) / 3600
    assert planned <= 1.9 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": 1.9}))
