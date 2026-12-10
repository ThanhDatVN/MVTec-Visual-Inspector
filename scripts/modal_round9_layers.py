"""R34b: replay-gated matched PCA study with a separate closed CPU sub-envelope."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_layer_geometry import geometry_exposure
from modal_round7_common import attempt, reserve_slots
from modal_round7_nn import preflight_compute
from modal_round9_common import make_payload as layer_payload
from modal_round9_pca import compute
from modal_round9_probe import smoke_compute
from modal_round9_score import evaluate

STUDY = "round9-layer-controls"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round9-layer-controls", image=baseline.image)


def make_payload():
    payload, rates, audit = layer_payload(["modal_round9_layers.py", "modal_round9_pca.py", "modal_round9_probe.py", "modal_layer_geometry.py"], "pca")
    parent = baseline.REPO / "reports/studies/modal/round9-replay"
    final = json.loads((parent / "final-billing-and-apps.json").read_text())
    assert final["root_call"]["status"] == "completed" and final["root_call"]["passed"]
    assert all(final["source_checks"].values())
    assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    old = json.loads((parent / "launch.json").read_text())
    for cat in payload["contract"]["categories"]:
        assert json.loads((parent / cat / "replay.json").read_text())["passed"]
    payload.update(replay_directory=old["remote_directory"],
                   replay_receipt_sha256={c: hashlib.sha256((parent / c / "replay.json").read_bytes()).hexdigest()
                                          for c in payload["contract"]["categories"]},
                   probe_decoder=json.loads((baseline.REPO / "configs/experiments/modal/round8-reconstruction-v1.json").read_text())["decoder"])
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    audit["cpu_replay_closed"] = True
    audit["cpu_replay_active_estimate_usd"] = json.loads((parent / "budget-ledger.json").read_text())["measured_active_usd"]
    return payload, rates, audit


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=300, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=1, scaledown_window=2, retries=0)
def smoke(payload, directory, hourly):
    return attempt(payload, directory, "smoke", 300, hourly, lambda: smoke_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=2, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-normal", 600, hourly, lambda: compute(cat, "validation", payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=900, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0,
              max_containers=2, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-public", 900, hourly, lambda: compute(cat, "test_public", payload, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly):
    def compute_score():
        result = evaluate(cat, payload, directory)
        result["geometry_exposure"] = geometry_exposure(cat, payload)
        baseline.write_json(Path(directory) / cat / "evaluation.json", result)
        baseline.results.commit()
        return result

    return attempt(payload, directory, cat + "-score", 900, hourly, compute_score)


@app.function(cpu=0.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    folder, cfg = Path(directory), payload["contract"]
    slots = [("controller", 18000, rates["controller"]), ("preflight", 120, rates["cpu"]), ("smoke", 300, rates["gpu"])]
    for stage, seconds, rate in (("normal", 600, "gpu"), ("public", 900, "gpu"), ("score", 900, "cpu")):
        slots += [(c + "-" + stage, seconds, rates[rate]) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    def one(fn, stage, rate):
        job = fn.spawn(payload, directory, rate)
        status["phase"], calls[stage] = stage, job.object_id
        persist()
        result = job.get()
        baseline.results.reload()
        return result

    def batch(fn, stage, rate):
        jobs = {c: fn.spawn(c, payload, directory, rate) for c in cfg["categories"]}
        status["phase"] = stage
        calls.update({c + "-" + stage: j.object_id for c, j in jobs.items()})
        persist()
        rows, errors = {}, []
        for cat, job in jobs.items():
            try:
                rows[cat] = job.get()
            except Exception as exc:
                errors.append(cat + ": " + str(exc)[:300])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        return rows

    def stop(phase):
        result = {"status": "completed", "phase": phase, "passed": False, "public_evaluated": False,
                  "production_promotion": False}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase=phase, passed=False)
        persist()
        return status

    try:
        persist()
        if not one(preflight, "preflight", rates["cpu"])["passed"]:
            return stop("stopped_preflight_gate")
        if not one(smoke, "smoke", rates["gpu"])["passed"]:
            return stop("stopped_smoke_gate")
        rows = batch(normal, "normal", rates["gpu"])
        if not all(r["passed"] for r in rows.values()):
            return stop("stopped_normal_gate")
        batch(public, "public", rates["gpu"])
        rows = batch(score, "score", rates["cpu"])
        from modal_pca_native_fusion_report import decision

        pairs = {c: {"control": r["aupro_005"]["late48_s4"], "candidate": r["aupro_005"]["group48_s4"]} for c, r in rows.items()}
        primary = decision({"replay_passed": True, "categories": pairs}, cfg)
        pairs = {c: {"control": r["aupro_005"]["anchor64_s0"], "candidate": r["aupro_005"]["group48_s4"]} for c, r in rows.items()}
        anchor = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg["anchor_decision"]})
        passed = primary["passes_fusion_pilot"] and anchor["passes_fusion_pilot"]
        result = {"status": "completed", "public_evaluated": True, "passed": passed, "categories": rows,
                  "primary_gate": primary, "pca_anchor_gate": anchor, "cached_decoders_replayed": True,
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
    planned = (3450 * rates["gpu"] + 2010 * rates["cpu"] + 18030 * rates["controller"]) / 3600
    if planned > 5.15 or (ROOT / "launch.json").exists():
        raise ValueError("existing launch or PCA cap exceeded")
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                         "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": 5.15}))
