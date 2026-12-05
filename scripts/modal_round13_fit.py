"""R41: measured-timeout four-head training, no validation/public inference."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_round7_common import attempt, reserve_slots
from modal_round11_common import preflight_compute
from modal_round13_common import make_payload, read
from modal_round13_train import fit

STUDY = "round13-four-head-fit"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def payload_with_profile():
    payload, rates, audit = make_payload(STUDY, ["modal_round13_fit.py", "modal_round13_train.py"], 1.9)
    parent = baseline.REPO / "reports/studies/modal/round13-cache-smoke"
    final, result = [read(parent / n) for n in ("final-billing-and-apps.json", "result.json")]
    assert final["root_call"]["status"] == "completed" and final["root_call"]["passed"]
    assert all(final["source_checks"].values()) and read(parent / "closeout.json")["owned_app_info"]["lifecycle"]["state"] == "stopped"
    profiles = {c: read(parent / c / "profile.json") for c in payload["contract"]["categories"]}
    assert all(r["passed"] for r in profiles.values()) and result["passed"]
    fill = max(r["cache"]["fill_seconds"] for r in profiles.values())
    step = max(max(r["four_head_step_seconds"]) for r in profiles.values())
    selection = max(r["selection8_four_head_seconds"] for r in profiles.values())
    teacher = max(max(r["cache"]["teacher_seconds_including_RGB_verification"]) for r in profiles.values())
    needed = math.ceil((60 + 1.25 * (fill + 500 * step + 7 * selection + 8 * teacher)) / 60) * 60
    assert needed == payload["contract"]["measured_required_timeout_seconds"] <= 600
    payload["profile_reference"] = {"result_sha256": hashlib.sha256((parent / "result.json").read_bytes()).hexdigest(),
                                    "profile_sha256": {c: hashlib.sha256((parent / c / "profile.json").read_bytes()).hexdigest() for c in profiles}}
    from modal_head_common import fingerprint

    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    audit["measured_required_fit_timeout_seconds"] = needed
    return payload, rates, audit


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-fit", 600, hourly, lambda: fit(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    reserve_slots(payload, directory, [("controller", 10800, rates["controller"]), ("preflight", 120, rates["cpu"])] +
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
