"""R46: replay both known seed0 arms before testing paired mining seed1/2."""
from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_round14_common import STUDIES, attempt, closed, payload_for, read, reserve, sha
from modal_round14_common import preflight as preflight_compute
from modal_round14_query import compute
from modal_seed_replication import gates_for

STUDY = "round14-seed-screen"
ROOT = STUDIES / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def payload_with_fit():
    p, rates, audit = payload_for(STUDY, ["modal_round14_train.py", "modal_round14_fit.py", "modal_round14_query.py", "modal_round14_screen.py", "modal_seed_replication.py"])
    old, result = closed("round14-seed-fit")
    assert result["passed"] and old["payload"]["design"] == p["design"]
    assert old["payload"]["prepared"]["sha256"] == p["prepared"]["sha256"]
    p["prepared"] = old["payload"]["prepared"]
    p["trained_parent"] = {"directory": old["remote_directory"], "identity": old["payload"]["identity"],
                           "fit_receipt_sha256": {c: sha(STUDIES / "round14-seed-fit" / c / "fit-receipt.json") for c in p["contract"]["categories"]}}
    p["public_records"] = {c: read(STUDIES / "round13-four-head-screen" / c / "inference.json")["records"] for c in p["contract"]["categories"]}
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    return p, rates, audit


def score_maps(cat, p, directory, legacy):
    import numpy as np
    from modal_round9_score import score_records

    baseline.data.reload()
    folder = Path(directory) / cat
    names = ["mean_std_s0", "mean_hm_s0"] if legacy else p["design"]["arms"]
    if not legacy:
        assert all(read(Path(directory) / c / "replay.json")["passed"] for c in p["contract"]["categories"])
    rows = read(folder / "inference.json")["records"]

    def load(row):
        path = Path(directory) / row["path"]
        assert sha(path) == row["sha256"] and verified(path, row["key"])
        with np.load(path, allow_pickle=False) as z:
            return {n: z[n].copy() for n in names}

    result = score_records(rows, names, load, p, cat)
    if legacy:
        root = Path("/results" + p["assets"]["remote_directory"])
        assert sha(root / "reference.json") == p["assets"]["reference_sha256"]
        old = read(root / "reference.json")["categories"][cat]["expected_metrics"]
        errors = {n: {s: abs(result["aupro_005"][n + "_s0"][s] - old[n][s]) for s in ("all", "regular", "shift")} for n in old}
        assert max(v for r in errors.values() for v in r.values()) <= 1e-10
        result.update(passed=True, absolute_errors=errors, new_seed_gt_scored=False)
    else:
        replay = read(folder / "replay.json")
        result["aupro_005"].update(replay["aupro_005"])
        result["diagnostics"].update(replay["diagnostics"])
        result["aupro_005"]["pca_mean"] = p["comparison"]["round9-fixed-mean"]["metrics"][cat]["aupro_005"]["mean"]
    baseline.write_json(folder / ("replay.json" if legacy else "evaluation.json"), result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(p, directory, hourly):
    return attempt(p, directory, "preflight", 120, hourly, lambda: preflight_compute(p, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=300, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-normal", 300, hourly, lambda: compute(cat, "validation", p, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def public(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-public", 600, hourly, lambda: compute(cat, "test_public", p, directory))


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def replay(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-replay", 600, hourly, lambda: score_maps(cat, p, directory, True))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-score", 900, hourly, lambda: score_maps(cat, p, directory, False))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    cfg = p["contract"]
    slots = [("controller", 18000, rates["controller"]), ("preflight", 120, rates["cpu"])]
    slots += [(c + "-" + s, seconds, rates[rate]) for s, seconds, rate in
              (("normal", 300, "gpu"), ("public", 600, "gpu"), ("replay", 600, "cpu"), ("score", 900, "cpu")) for c in cfg["categories"]]
    reserve(p, directory, slots)
    status, calls = {"status": "running", "phase": "preflight"}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    def batch(fn, phase, rate):
        status["phase"] = phase
        jobs = {c: fn.spawn(c, p, directory, rates[rate]) for c in cfg["categories"]}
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

    try:
        job = preflight.spawn(p, directory, rates["cpu"])
        calls["preflight"] = job.object_id
        persist()
        assert job.get()["passed"]
        baseline.results.reload()
        assert all(r["passed"] for r in batch(normal, "normal", "gpu").values())
        batch(public, "public", "gpu")
        assert all(r["passed"] for r in batch(replay, "replay", "cpu").values())
        rows = batch(score, "score", "cpu")
        gates = gates_for(rows, cfg)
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
    p, rates, audit = payload_with_fit()
    planned = (1920 * rates["gpu"] + 3270 * rates["cpu"] + 18030 * rates["controller"]) / 3600
    assert planned <= 3.2 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
