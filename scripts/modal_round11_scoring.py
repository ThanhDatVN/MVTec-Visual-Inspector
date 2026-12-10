"""R37: a bounded, scoring-only ablation on the immutable R33 pointwise decoder."""
from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import verified
from modal_round7_common import attempt, reserve_slots
from modal_round11_common import make_payload, preflight_compute, read
from modal_round11_query import fit_normal, public

STUDY = "round11-residual-scoring"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def records_loader(cat, payload, directory, names):
    import numpy as np

    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    metadata = read(Path(directory) / cat / "inference.json")
    assert metadata["backend"] == read(Path(directory) / cat / "normal.json")["backend"]
    records = metadata["records"]
    assert [r["id"] for r in records] == payload["public_order"][cat]

    def load(row):
        path = Path(directory) / row["path"]
        assert hash_file(path) == row["sha256"] and verified(path, row["key"])
        with np.load(path, allow_pickle=False) as z:
            return {n: z[n].copy() for n in names}

    return records, load


def replay_compute(cat, payload, directory):
    import cv2
    from modal_pca_native_fusion import accumulators, add_scores, finish

    cv2.setNumThreads(4)
    records, load = records_loader(cat, payload, directory, ("cosine",))
    expected_gt = {r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"}
    acc = accumulators(records)
    for row in records:
        add_scores(acc, load(row)["cosine"], row, expected_gt)
    metrics = finish(acc)
    expected = payload["frozen_r33"]["metrics"][cat]["aupro_005"]["pointwise"]
    errors = {s: abs(metrics[s] - expected[s]) for s in ("all", "regular", "shift")}
    result = {"passed": max(errors.values()) <= 1e-10, "aupro_005": metrics, "absolute_errors": errors,
              "candidate_gt_scoring_opened": False, "public_images": len(records)}
    baseline.write_json(Path(directory) / cat / "replay.json", result)
    baseline.results.commit()
    return result


def score_compute(cat, payload, directory):
    from modal_round9_score import score_records

    for c in payload["contract"]["categories"]:
        assert read(Path(directory) / c / "replay.json")["passed"]
    names = ("aligned_l2", "residual_z")
    records, load = records_loader(cat, payload, directory, names)
    result = score_records(records, names, load, payload, cat)
    result["aupro_005"]["cosine"] = read(Path(directory) / cat / "replay.json")["aupro_005"]
    for study, arm in (("round9-layer-controls", "anchor64_s0"), ("round9-fixed-mean", "mean")):
        result["aupro_005"][arm] = payload["comparison"][study]["metrics"][cat]["aupro_005"][arm]
    result.update(geometry_exposure=payload["comparison"]["round9-layer-controls"]["metrics"][cat]["geometry_exposure"],
                  cosine_replay_passed=True, new_optimizer_steps=0)
    baseline.write_json(Path(directory) / cat / "evaluation.json", result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-fit-normal", 600, hourly, lambda: fit_normal(cat, payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def infer_public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-public", 600, hourly, lambda: public(cat, payload, directory))


@app.function(cpu=4, memory=16384, timeout=400, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def replay(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-replay", 400, hourly, lambda: replay_compute(cat, payload, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-score", 900, hourly, lambda: score_compute(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg, folder = payload["contract"], Path(directory)
    slots = [("controller", 18000, rates["controller"]), ("preflight", 120, rates["cpu"])]
    slots += [(c + "-" + phase, seconds, rates[rate]) for phase, seconds, rate in
              (("fit-normal", 600, "gpu"), ("public", 600, "gpu"), ("replay", 400, "cpu"), ("score", 900, "cpu")) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    def batch(fn, phase, rate):
        status["phase"] = phase
        jobs = {c: fn.spawn(c, payload, directory, rates[rate]) for c in cfg["categories"]}
        calls.update({c + "-" + phase: j.object_id for c, j in jobs.items()})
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
        return rows

    def stop(phase):
        result = {"status": "completed", "phase": phase, "passed": False, "public_evaluated": False, "production_promotion": False}
        if phase == "stopped_normal_gate":
            result["normal_categories"] = {c: read(folder / c / "normal.json") for c in cfg["categories"]}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase=phase, passed=False)
        persist()
        return status

    try:
        job = preflight.spawn(payload, directory, rates["cpu"])
        calls["preflight"] = job.object_id
        persist()
        first = job.get()
        baseline.results.reload()
        if not first["passed"]:
            return stop("stopped_preflight_gate")
        if not all(r["passed"] for r in batch(normal, "fit-normal", "gpu").values()):
            return stop("stopped_normal_gate")
        batch(infer_public, "public", "gpu")
        if not all(r["passed"] for r in batch(replay, "replay", "cpu").values()):
            return stop("stopped_replay_gate")
        rows = batch(score, "score", "cpu")
        from modal_pca_native_fusion_report import decision

        gates = {}
        for name, control, rule in (("primary", "cosine", "decision"), ("pca_anchor", "anchor64_s0", "anchor_decision"),
                                     ("balanced_mean", "mean", "mean_decision"), ("residual_distribution", "aligned_l2", "distribution_decision")):
            pairs = {c: {"control": r["aupro_005"][control], "candidate": r["aupro_005"]["residual_z"]} for c, r in rows.items()}
            gates[name] = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg[rule]})
        passed = all(g["passes_fusion_pilot"] for g in gates.values())
        baseline.write_json(folder / "result.json", {"status": "completed", "passed": passed, "categories": rows, "gates": gates,
                            "public_evaluated": True, "production_promotion": False, "new_masks_scored": False,
                            "scope": "One primary residual distribution scorer; aligned L2 is a mechanism control, not a post-result replacement"})
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload()
    planned = (2520 * rates["gpu"] + 2870 * rates["cpu"] + 18030 * rates["controller"]) / 3600
    assert planned <= 4 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": 4}))
