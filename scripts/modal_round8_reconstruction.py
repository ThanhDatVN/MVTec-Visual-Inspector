"""R33: capped paired full-frame reconstruction training and conditional public screen."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round7_common import attempt, reserve_slots
from modal_round7_nn import preflight_compute
from modal_round8_query import compute, evaluate
from modal_round8_smoke import make_payload as smoke_payload
from modal_round8_train import fit

STUDY = "round8-reconstruction"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round8-reconstruction", image=baseline.image)


def make_payload():
    payload, rates, audit = smoke_payload()
    parent = baseline.REPO / "reports/studies/modal/round8-reconstruction-smoke"
    final = json.loads((parent / "final-billing-and-apps.json").read_text())
    smoke = json.loads((parent / "smoke.json").read_text())
    assert final["root_call"]["status"] == "completed" and final["root_call"]["passed"]
    assert all(final["source_checks"].values()) and smoke["passed"]
    assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    cfg = json.loads((baseline.REPO / "configs/experiments/modal/round8-reconstruction-v1.json").read_text())
    assert cfg["decoder"] == payload["contract"]["decoder"]
    assert cfg["teacher_layers"] == payload["contract"]["teacher_layers"]
    assert cfg["budget_usd"] == 7.6 and cfg["steps"] == 500
    assert cfg["categories"] == payload["contract"]["categories"]
    t = max(max(r["warm_teacher_seconds"]) + max(r["paired_head_step_seconds"]) for r in smoke["categories"].values())
    assert math.ceil((120 + 500 * 1.4 * t + 7 * 8 * t) / 60) * 60 == cfg["execution"]["fit_timeout_seconds"] == 1320
    assert audit["gross_before_usd"] + cfg["budget_usd"] + 2 <= 25
    for name in ("modal_round8_reconstruction.py", "modal_round8_train.py", "modal_round8_query.py"):
        payload["sources"][name] = hashlib.sha256((baseline.REPO / "scripts" / name).read_bytes()).hexdigest()
    payload.update(contract=cfg, roles={c: {"fit": ids[:48], "selection": ids[48:56], "audit": ids[56:]}
                                       for c, ids in payload["normal_ids"].items()},
                   smoke_sha256=hashlib.sha256((parent / "smoke.json").read_bytes()).hexdigest())
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    audit.update(new_cap_usd=cfg["budget_usd"], smoke_timing_t_seconds=t,
                 training_timeout_seconds=1320, normal_smoke_closed=True)
    return payload, rates, audit


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=1320, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=2, scaledown_window=2, retries=0)
def training(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-fit", 1320, hourly, lambda: fit(cat, payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=2, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-normal", 600, hourly, lambda: compute(cat, "validation", payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=2, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-public", 600, hourly, lambda: compute(cat, "test_public", payload, directory))


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-score", 600, hourly, lambda: evaluate(cat, payload, directory))


@app.function(cpu=0.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg, folder = payload["contract"], Path(directory)
    slots = [("controller", 18000, rates["controller"]), ("preflight", 120, rates["cpu"])]
    for stage, seconds, rate in (("fit", 1320, "gpu"), ("normal", 600, "gpu"), ("public", 600, "gpu"), ("score", 600, "cpu")):
        slots += [(c + "-" + stage, seconds, rates[rate]) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    def batch(fn, phase, rate):
        status["phase"] = phase
        jobs = {c: fn.spawn(c, payload, directory, rate) for c in cfg["categories"]}
        calls.update({c + "-" + phase: j.object_id for c, j in jobs.items()})
        persist()
        rows, errors = {}, []
        for c, job in jobs.items():
            try:
                rows[c] = job.get()
            except Exception as exc:
                errors.append(c + ": " + str(exc)[:300])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        return rows

    def stop(phase):
        result = {"status": "completed", "phase": phase, "passed": False,
                  "public_evaluated": False, "production_promotion": False}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase=phase, passed=False)
        persist()
        return status

    try:
        call = preflight.spawn(payload, directory, rates["cpu"])
        calls["preflight"] = call.object_id
        persist()
        if not call.get()["passed"]:
            return stop("stopped_preflight_gate")
        baseline.results.reload()
        fits = batch(training, "fit", rates["gpu"])
        if not all(r["passed"] for r in fits.values()):
            return stop("stopped_normal_fit_gate")
        normals = batch(normal, "normal", rates["gpu"])
        if not all(r["passed"] for r in normals.values()):
            return stop("stopped_calibration_gate")
        batch(public, "public", rates["gpu"])
        rows = batch(score, "score", rates["cpu"])
        from modal_pca_native_fusion_report import decision

        pairs = {c: {"control": r["aupro_005"]["pointwise"], "candidate": r["aupro_005"]["contextual"]} for c, r in rows.items()}
        primary = decision({"replay_passed": True, "categories": pairs}, cfg)
        pairs = {c: {"control": r["aupro_005"]["pca"], "candidate": r["aupro_005"]["contextual"]} for c, r in rows.items()}
        anchor = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg["anchor_decision"]})
        passed = primary["passes_fusion_pilot"] and anchor["passes_fusion_pilot"]
        result = {"status": "completed", "passed": passed, "public_evaluated": True, "categories": rows,
                  "primary_gate": primary, "pca_anchor_gate": anchor,
                  "fusion_evaluated": False, "production_promotion": False}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload()
    planned = (2 * 1350 * rates["gpu"] + 4 * 630 * rates["gpu"] + (150 + 2 * 630) * rates["cpu"]
               + 18030 * rates["controller"]) / 3600
    if planned > 7.6 or (ROOT / "launch.json").exists():
        raise ValueError("existing launch or budget exceeded")
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"),
                         "call_id": call.object_id, "payload": payload, "rates": rates,
                         "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": call.object_id, "planned_usd": planned, "cap_usd": 7.6}))
