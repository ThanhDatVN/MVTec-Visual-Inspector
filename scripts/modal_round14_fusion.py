"""R47: fixed seed0 mining supplier after both new seeds pass replication."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round7_common import attempt, reserve_slots
from modal_round10_fusion import inputs

STUDY = "round14-fusion"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def read(path):
    return json.loads(path.read_text())


def make_payload():
    from modal_round14_common import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    _, replication = closed("round14-seed-screen")
    assert replication["passed"] and all(g["passes_fusion_pilot"] for g in replication["gates"].values())
    root = baseline.REPO / "reports/studies/modal"
    payload = read(root / "round10-balanced-fusion/launch.json")["payload"]
    cfg = read(baseline.REPO / "configs/experiments/modal/round14-fusion-v1.json")
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    assert cfg["budget_usd"] == .25 and gross + .25 + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    parent = root / "round13-four-head-screen"
    old = read(parent / "launch.json")
    live = workspace.billing.rates()
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    payload.update(contract=cfg, mean_source={"directory": old["remote_directory"],
        "metadata_sha256": {c: hashlib.sha256((parent / c / "inference.json").read_bytes()).hexdigest() for c in cfg["categories"]}},
        replication_result_sha256=hashlib.sha256((root / "round14-seed-screen/result.json").read_bytes()).hexdigest())
    names = set(payload["sources"]) | {"modal_round14_fusion.py", "modal_round14_common.py"}
    payload["sources"] = {n: hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest() for n in names}
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    return payload, rates, {"gross_before_usd": gross, "new_cap_usd": .25, "legacy_and_unmetered_reserve_usd": 2,
                            "main_cap_usd": 25, "scope": "Fixed R42 mean_hm seed0; conditional R43 stays unlaunched; no best-seed selection"}


def compute(cat, mode, payload, directory):
    import cv2
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    records, load, expected = inputs(cat, payload)
    folder = Path(directory) / cat
    acc = accumulators(records)
    output, support = [], {"quarter_pixels": 0, "b_active": 0, "anchor_boost_active": 0, "mean_boost_active": 0,
                           "boost_changed": 0, "boost_increased": 0, "boost_decreased": 0, "boost_abs_change_sum": 0.0}
    if mode == "candidate":
        # Global barrier: both categories must replay before any mean array is opened.
        for c in payload["contract"]["categories"]:
            assert read(Path(directory) / c / "replay.json")["passed"]
        mean_root = Path("/results" + payload["mean_source"]["directory"])
        receipt = mean_root / cat / "inference.json"
        assert hash_file(receipt) == payload["mean_source"]["metadata_sha256"][cat]
        candidate_rows = {r["id"]: r for r in read(receipt)["records"]}
        assert set(candidate_rows) == {r["id"] for r in records}
    for i, row in enumerate(records):
        b, anchor = load(row)
        old_boost = .1 * np.clip(anchor - 1, 0, 3) * (b >= 1)
        control = b + old_boost
        if mode == "replay":
            value = control
        else:
            candidate_row = candidate_rows[row["id"]]
            path = mean_root / candidate_row["path"]
            assert hash_file(path) == candidate_row["sha256"] and verified(path, candidate_row["key"])
            assert candidate_row["native"] == row["native"] and candidate_row["label"] == row["label"]
            with np.load(path, allow_pickle=False) as z:
                mean = z["mean_hm"].copy()
            assert mean.shape == b.shape and np.isfinite(mean).all()
            boost = .1 * np.clip(mean - 1, 0, 3) * (b >= 1)
            value = b + boost
            target = folder / "test_public" / (fingerprint(row["id"])[:24] + ".npz")
            artifact_key = fingerprint({"b": row["b_reference"]["sha256"], "mean": hash_file(path), "policy": payload["identity"]})
            save_npz(target, {"control": control, "candidate": value}, artifact_key)
            with np.load(target, allow_pickle=False) as z:
                assert np.array_equal(z["control"], control) and np.array_equal(z["candidate"], value)
            output.append({k: row[k] for k in ("id", "native", "label", "mask")} | {
                "path": target.relative_to(Path(directory)).as_posix(), "key": artifact_key, "sha256": hash_file(target)})
            for name, count in (("quarter_pixels", b.size), ("b_active", (b >= 1).sum()), ("anchor_boost_active", (old_boost > 0).sum()),
                                ("mean_boost_active", (boost > 0).sum()), ("boost_changed", (boost != old_boost).sum()),
                                ("boost_increased", (boost > old_boost).sum()), ("boost_decreased", (boost < old_boost).sum())):
                support[name] += int(count)
            support["boost_abs_change_sum"] += float(np.abs(boost - old_boost).sum(dtype=np.float64))
        add_scores(acc, value, row, expected)
        if i % 40 == 0:
            print(f"{cat} {mode}: {i + 1}/{len(records)}", flush=True)
    metrics = finish(acc)
    if mode == "replay":
        errors = {s: abs(metrics[s] - payload["expected_f7"][cat][s]) for s in ("all", "regular", "shift")}
        assert max(errors.values()) <= 1e-10, f"historical F7 replay failed: {errors}"
        result = {"passed": True, "aupro_005": metrics, "absolute_errors": errors, "mean_arrays_opened": 0, "images": len(records)}
    else:
        baseline.write_json(folder / "inference.json", {"records": output, "public_rgb_opened": 0})
        result = {"control": read(folder / "replay.json")["aupro_005"], "candidate": metrics,
                  "support_diagnostic": support, "images": len(records), "new_teacher_inference": False}
    baseline.write_json(folder / ("replay.json" if mode == "replay" else "evaluation.json"), result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=400, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def replay_worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-replay", 400, hourly, lambda: compute(cat, "replay", payload, directory))


@app.function(cpu=4, memory=16384, timeout=500, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def candidate_worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-candidate", 500, hourly, lambda: compute(cat, "candidate", payload, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg, folder = payload["contract"], Path(directory)
    slots = [("controller", 7200, rates["controller"])]
    slots += [(c + "-" + m, sec, rates["cpu"]) for m, sec in (("replay", 400), ("candidate", 500)) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "replay"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    try:
        for mode in ("replay", "candidate"):
            status["phase"] = mode
            fn = replay_worker if mode == "replay" else candidate_worker
            jobs = {c: fn.spawn(c, payload, directory, rates["cpu"]) for c in cfg["categories"]}
            calls.update({c + "-" + mode: j.object_id for c, j in jobs.items()})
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
        from modal_pca_native_fusion_report import decision

        gate = decision({"replay_passed": True, "categories": rows}, cfg)
        result = {"status": "completed", "categories": rows, "primary_gate": gate, "passed": gate["passes_fusion_pilot"],
                  "public_evaluated": True, "production_promotion": False, "new_masks_scored": False}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload()
    planned = (1920 * rates["cpu"] + 7230 * rates["controller"]) / 3600
    assert planned <= .25 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
