"""R42: exact cached legacy replay, then the preregistered four-head quality screen."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_round7_common import attempt, reserve_slots
from modal_round11_common import frozen_folder, preflight_compute
from modal_round13_common import make_payload, read
from modal_round13_query import compute

STUDY = "round13-four-head-screen"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def payload_with_fit():
    payload, rates, audit = make_payload(STUDY, ["modal_round13_fit.py", "modal_round13_train.py", "modal_round13_query.py", "modal_round13_screen.py"], 2.8)
    parent = baseline.REPO / "reports/studies/modal/round13-four-head-fit"
    final, old = [read(parent / n) for n in ("final-billing-and-apps.json", "launch.json")]
    assert final["root_call"]["status"] == "completed" and final["root_call"]["passed"] and all(final["source_checks"].values())
    assert read(parent / "closeout.json")["owned_app_info"]["lifecycle"]["state"] == "stopped"
    assert old["payload"]["design"] == payload["design"]
    assert all(read(parent / c / "fit-receipt.json")["passed"] for c in payload["contract"]["categories"])
    payload["trained_parent"] = {"directory": old["remote_directory"], "identity": old["payload"]["identity"],
        "fit_receipt_sha256": {c: hashlib.sha256((parent / c / "fit-receipt.json").read_bytes()).hexdigest() for c in payload["contract"]["categories"]}}
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    return payload, rates, audit


def legacy_replay(cat, payload, directory):
    import cv2
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    baseline.data.reload()
    parent, _ = frozen_folder(cat, payload)
    records = read(parent / "inference.json")["records"]
    assert [r["id"] for r in records] == payload["public_order"][cat]
    expected = {r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"}
    acc = accumulators(records)
    for row in records:
        path = Path("/results" + payload["frozen_r33"]["directory"]) / row["path"]
        assert hash_file(path) == row["sha256"] and verified(path, row["key"])
        with np.load(path, allow_pickle=False) as z:
            add_scores(acc, z["pointwise"], row, expected)
    metrics = finish(acc)
    old = payload["frozen_r33"]["metrics"][cat]["aupro_005"]["pointwise"]
    errors = {s: abs(metrics[s] - old[s]) for s in ("all", "regular", "shift")}
    result = {"passed": max(errors.values()) <= 1e-10, "aupro_005": metrics, "absolute_errors": errors, "new_public_rgb_opened": 0}
    baseline.write_json(Path(directory) / cat / "replay.json", result)
    baseline.results.commit()
    return result


def evaluate(cat, payload, directory):
    import numpy as np
    from modal_round9_score import score_records

    from inspector.utils.hashing import hash_file

    assert all(read(Path(directory) / c / "replay.json")["passed"] for c in payload["contract"]["categories"])
    records = read(Path(directory) / cat / "inference.json")["records"]
    names = payload["design"]["arms"]

    def load(row):
        path = Path(directory) / row["path"]
        assert hash_file(path) == row["sha256"] and verified(path, row["key"])
        with np.load(path, allow_pickle=False) as z:
            return {n: z[n].copy() for n in names}

    result = score_records(records, names, load, payload, cat)
    result["aupro_005"]["frozen_cosine"] = read(Path(directory) / cat / "replay.json")["aupro_005"]
    result["aupro_005"]["mean"] = payload["comparison"]["round9-fixed-mean"]["metrics"][cat]["aupro_005"]["mean"]
    result["geometry_exposure"] = payload["comparison"]["round9-layer-controls"]["metrics"][cat]["geometry_exposure"]
    result["factorial_interaction"] = {s: result["aupro_005"]["split_hm"][s] - result["aupro_005"]["split_std"][s] -
                                      result["aupro_005"]["mean_hm"][s] + result["aupro_005"]["mean_std"][s] for s in ("all", "regular", "shift")}
    baseline.write_json(Path(directory) / cat / "evaluation.json", result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(cpu=4, memory=16384, timeout=400, volumes=baseline.mounts, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def replay(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-replay", 400, hourly, lambda: legacy_replay(cat, payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=300, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-normal", 300, hourly, lambda: compute(cat, "validation", payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=480, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-public", 480, hourly, lambda: compute(cat, "test_public", payload, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-score", 900, hourly, lambda: evaluate(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg = payload["contract"]
    slots = [("controller", 18000, rates["controller"]), ("preflight", 120, rates["cpu"])]
    slots += [(c + "-" + s, seconds, rates[rate]) for s, seconds, rate in
              (("replay", 400, "cpu"), ("normal", 300, "gpu"), ("public", 480, "gpu"), ("score", 900, "cpu")) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    def batch(fn, phase, rate):
        status["phase"] = phase
        jobs = {c: fn.spawn(c, payload, directory, rates[rate]) for c in cfg["categories"]}
        calls.update({c + "-" + phase: j.object_id for c, j in jobs.items()})
        persist()
        rows, errors = {}, []
        for c, job in jobs.items():
            try:
                rows[c] = job.get()
            except Exception as exc:
                errors.append(c + ": " + str(exc)[:400])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        return rows

    def stop(phase):
        baseline.write_json(Path(directory) / "result.json", {"passed": False, "phase": phase, "public_evaluated": False, "production_promotion": False})
        status.update(status="completed", phase=phase, passed=False)
        persist()
        return status

    try:
        job = preflight.spawn(payload, directory, rates["cpu"])
        calls["preflight"] = job.object_id
        persist()
        assert job.get()["passed"]
        baseline.results.reload()
        if not all(r["passed"] for r in batch(replay, "replay", "cpu").values()):
            return stop("stopped_legacy_replay_gate")
        if not all(r["passed"] for r in batch(normal, "normal", "gpu").values()):
            return stop("stopped_normal_gate")
        batch(public, "public", "gpu")
        rows = batch(score, "score", "cpu")
        from modal_pca_native_fusion_report import decision

        gates = {}
        for label, control, rule in (("paired_control", "mean_std", "decision"), ("frozen_legacy", "frozen_cosine", "legacy_decision"),
                                      ("balanced_mean", "mean", "mean_decision"), ("routing_only", "split_std", "single_arm_decision"),
                                      ("mining_only", "mean_hm", "single_arm_decision")):
            pairs = {c: {"control": r["aupro_005"][control], "candidate": r["aupro_005"]["split_hm"]} for c, r in rows.items()}
            gates[label] = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg[rule]})
        passed = all(g["passes_fusion_pilot"] for g in gates.values())
        baseline.write_json(Path(directory) / "result.json", {"passed": passed, "categories": rows, "gates": gates,
                            "public_evaluated": True, "production_promotion": False, "new_masks_scored": False})
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = payload_with_fit()
    planned = (1680 * rates["gpu"] + 2870 * rates["cpu"] + 18030 * rates["controller"]) / 3600
    assert planned <= 2.8 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": 2.8}))
