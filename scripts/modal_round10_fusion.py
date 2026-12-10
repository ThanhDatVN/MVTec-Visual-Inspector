"""One fixed F7 supplier replacement, opened after exact historical F7 replay."""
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

STUDY = "round10-balanced-fusion"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def read(path):
    return json.loads(path.read_text())


def make_payload():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    root = baseline.REPO / "reports/studies/modal"
    parent = root / "round9-fixed-mean"
    final = read(parent / "final-billing-and-apps.json")
    assert final["root_call"]["status"] == "completed" and final["root_call"]["passed"]
    assert all(final["source_checks"].values()) and final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    old = read(parent / "launch.json")
    payload = old["payload"]
    cfg = read(baseline.REPO / "configs/experiments/modal/round10-balanced-fusion-v1.json")
    assert cfg["budget_usd"] == .25
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    assert gross + .25 + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    live = workspace.billing.rates()
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    reference = root / "round10-b-reference"
    bridge = read(reference / "transfer.json")
    assert bridge["reference_sha256"] == hashlib.sha256((reference / "reference.json").read_bytes()).hexdigest()
    expected = read(root / "round6-response/result.json")["categories"]
    payload.update(contract=cfg, b_reference=bridge,
                   public_order={c: [r["id"] for r in bridge["reference"]["categories"][c]["records"]] for c in cfg["categories"]},
                   mean_source={"directory": old["remote_directory"], "identity": old["payload"]["identity"],
                                "normal_sha256": {c: hashlib.sha256((parent / c / "normal.json").read_bytes()).hexdigest() for c in cfg["categories"]}},
                   expected_f7={c: expected[c]["aupro_005"]["raw"] for c in cfg["categories"]})
    for n in ("modal_round10_fusion.py", "modal_head_common.py", "modal_round2_common.py", "modal_baseline.py"):
        payload["sources"][n] = hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest()
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    return payload, rates, {"gross_before_usd": gross, "new_cap_usd": .25, "legacy_and_unmetered_reserve_usd": 2,
                           "main_cap_usd": 25, "legacy_exposure_preserved": old["budget_guard"]["legacy_exposure_preserved"]}


def inputs(cat, payload):
    import numpy as np

    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    bridge = payload["b_reference"]
    base = Path("/results" + bridge["remote_directory"])
    assert hash_file(base / "reference.json") == bridge["reference_sha256"]
    assert read(base / "reference.json") == bridge["reference"]
    parent = Path("/results" + payload["parent_r34"]["directory"])
    receipt = parent / cat / "inference.json"
    assert hash_file(receipt) == payload["parent_r34"]["metadata_sha256"][cat]["inference.json"]
    source = {r["id"]: r for r in read(receipt)["records"]}
    refs = bridge["reference"]["categories"][cat]["records"]
    assert set(source) == {r["id"] for r in refs}
    records = []
    for r in refs:
        old = source[r["id"]]
        assert all(r[k] == old[k] for k in ("native", "label"))
        records.append({**old, "b_reference": r})

    def load(row):
        r = row["b_reference"]
        path = base / r["path"]
        assert hash_file(path) == r["sha256"] and verified(path, r["key"])
        with np.load(path, allow_pickle=False) as z:
            assert z.files == ["control"]
            b = z["control"].copy()
        assert b.dtype.str == r["dtype"] and list(b.shape) == r["shape"]
        assert hashlib.sha256(b.tobytes(order="C")).hexdigest() == r["array_sha256"]
        path = parent / row["path"]
        assert hash_file(path) == row["sha256"] and verified(path, row["key"])
        with np.load(path, allow_pickle=False) as z:
            anchor = z["anchor64_s0"].copy()
        assert b.shape == anchor.shape and np.isfinite(b).all() and np.isfinite(anchor).all()
        return b, anchor

    assert [r["id"] for r in records] == payload["public_order"][cat]
    expected = {r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"}
    return records, load, expected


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
        normal = mean_root / cat / "normal.json"
        assert hash_file(normal) == payload["mean_source"]["normal_sha256"][cat]
        scale = read(normal)["mean_p95"]
    for i, row in enumerate(records):
        b, anchor = load(row)
        old_boost = .1 * np.clip(anchor - 1, 0, 3) * (b >= 1)
        control = b + old_boost
        if mode == "replay":
            value = control
        else:
            path = mean_root / cat / "test_public" / (fingerprint(row["id"])[:24] + ".npz")
            key = fingerprint({"source_sha": row["sha256"], "scale": scale, "policy": payload["mean_source"]["identity"]})
            assert verified(path, key)
            with np.load(path, allow_pickle=False) as z:
                mean = z["mean"].copy()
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
