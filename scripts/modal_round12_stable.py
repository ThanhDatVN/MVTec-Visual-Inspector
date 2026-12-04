"""Conditional R39: robust image-wise residual bias, with frozen R37 normal variance."""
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
from modal_round11_common import preflight_compute, read
from modal_round11_query import load_network, to_device, torch_scores
from modal_round11_scoring import records_loader

STUDY = "round12-robust-location-stable"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def make_payload():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    root = baseline.REPO / "reports/studies/modal"
    parent = root / "round11-residual-scoring"
    old = read(parent / "launch.json")
    final, result, closeout = [read(parent / n) for n in ("final-billing-and-apps.json", "result.json", "closeout.json")]
    assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
    assert closeout["owned_app_info"]["lifecycle"]["state"] == "stopped" and closeout["visible_active_mvi_tasks"] == 0
    assert result["public_evaluated"]
    if result["passed"]:
        fusion = root / "round11-fusion"
        f = read(fusion / "final-billing-and-apps.json")
        assert f["root_call"]["status"] == "completed" and not read(fusion / "result.json")["passed"]
        assert all(f["source_checks"].values()) and read(fusion / "closeout.json")["owned_app_info"]["lifecycle"]["state"] == "stopped"
    cfg = read(baseline.REPO / "configs/experiments/modal/round12-robust-location-stable-v1.json")
    assert cfg["budget_usd"] == 3.3 and cfg["parts"] == 8
    predecessor = root / "round12-robust-location"
    failed = read(predecessor / "final-billing-and-apps.json")
    prior_budget = read(predecessor / "budget-ledger.json")
    assert failed["root_call"]["status"] == "failed" and failed["root_call"]["phase"] == "normal"
    assert all(failed["source_checks"].values())
    assert read(predecessor / "closeout.json")["owned_app_info"]["lifecycle"]["state"] == "stopped"
    assert all("median CUDA with indices" in a["error"] for a in prior_budget["attempts"] if a["status"] == "failed")
    base_cfg = read(baseline.REPO / "configs/experiments/modal/round12-robust-location-v1.json")
    assert {k: v for k, v in cfg.items() if k not in ("stage", "execution_recovery")} == {k: v for k, v in base_cfg.items() if k != "stage"}
    payload = old["payload"]
    for cat in cfg["categories"]:
        assert read(parent / cat / "normal.json")["passed"] and read(parent / cat / "replay.json")["passed"]
    assert all(hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest() == sha for n, sha in payload["sources"].items())
    payload.update(contract=cfg, parent_r37={"directory": old["remote_directory"],
        "result_sha256": hashlib.sha256((parent / "result.json").read_bytes()).hexdigest(), "metrics": result["categories"],
        "normal_sha256": {c: hashlib.sha256((parent / c / "normal.json").read_bytes()).hexdigest() for c in cfg["categories"]}})
    for n in ("modal_round12_location.py", "modal_robust_location.py", "modal_round12_stable.py", "modal_robust_location_stable.py"):
        payload["sources"][n] = hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest()
    payload["execution_recovery"] = {
        "predecessor": "round12-robust-location", "reason": "Deterministic CUDA median indices unsupported; stable sort with the identical lower-median order statistic",
        "prior_failed_active_usd": prior_budget["measured_active_usd"]["failed"],
        "prior_held_reservations_usd": prior_budget["held_reservations_usd"],
        "prior_unmatched_slots_retained": prior_budget["reservations_without_attempt_receipt"],
        "deterministic_mode_relaxed": False, "public_rgb_opened_by_predecessor": 0,
    }
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    assert gross + 3.3 + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    live = workspace.billing.rates()
    cpu, mem = float(live["cpu_hour_cost"]), float(live["mem_gib_hour_cost"])
    rates = {"cpu": 4 * cpu + 16 * mem, "gpu": float(live["gpu_hour_cost_h100"]) + 4 * cpu + 64 * mem,
             "controller": .125 * cpu + .5 * mem}
    return payload, rates, {"gross_before_usd": gross, "new_cap_usd": 3.3, "legacy_and_unmetered_reserve_usd": 2,
                           "main_cap_usd": 25, "legacy_exposure_preserved": old["budget_guard"]["legacy_exposure_preserved"]}


def parent_info(cat, payload):
    import numpy as np

    from inspector.utils.hashing import hash_file

    base = Path("/results" + payload["parent_r37"]["directory"])
    assert hash_file(base / "result.json") == payload["parent_r37"]["result_sha256"]
    path = base / cat / "normal.json"
    assert hash_file(path) == payload["parent_r37"]["normal_sha256"][cat]
    normal = read(path)
    info = normal["statistics"]
    path = base / info["path"]
    assert hash_file(path) == info["sha256"] and verified(path, info["key"])
    with np.load(path, allow_pickle=False) as z:
        fitted = {n: z[n].copy() for n in ("alpha", "mu", "denominator")}
    return base, normal, fitted


def scores(inference, fitted, parts):
    import torch
    from modal_robust_location_stable import torch_location

    groups, predictions, grid, _, _ = inference
    base = torch_scores(groups, predictions, fitted)["residual_z"]
    values = []
    with torch.autocast("cuda", enabled=False):
        for i, (f, p) in enumerate(zip(groups, predictions)):
            r = f.float() - fitted["alpha"][i] * p.float()
            location = torch_location(r, grid, parts)
            values.append(((r - location[:, None]) ** 2 / fitted["denominator"][i]).mean(dim=-1))
    return {"residual_z": base, "robust_location": sum(values) / 2}


def maps(inference, fitted, parts):
    from modal_round7_nn import nn_map

    _, _, grid, native, padded = inference
    return {n: nn_map(v[0].cpu().numpy(), grid, padded, native) for n, v in scores(inference, fitted, parts).items()}, native


def gpu_fixture():
    import numpy as np
    import torch
    from modal_robust_location_stable import numpy_location, torch_location

    rng = np.random.default_rng(22)
    r = rng.normal(size=(1, 13 * 19, 7)).astype(np.float32)
    expected = numpy_location(r.astype(np.float64), (19, 13))
    actual = torch_location(torch.as_tensor(r, device="cuda"), (19, 13)).cpu().numpy()
    error = float(np.max(np.abs(actual - expected)))
    assert error < 1e-6
    return {"numpy_cuda_location_max_abs": error}


def normal_compute(cat, payload, directory):
    import numpy as np
    import torch
    from modal_local_subspaces import replay_error
    from modal_round7_nn import calibration

    from inspector.utils.hashing import hash_file

    infer, backend, fit, _, _, _ = load_network(cat, payload)
    parent, old, fitted = parent_info(cat, payload)
    assert backend == old["backend"] and fit["sha256"] == old["weights_sha256"]
    device, parts = to_device(fitted), payload["contract"]["parts"]
    fixture = gpu_fixture()
    torch.cuda.reset_peak_memory_stats()
    means = {role: {n: [] for n in ("residual_z", "robust_location")} for role in ("fit", "selection", "audit")}
    for role in means:
        for i, identity in enumerate(payload["roles"][cat][role]):
            values = scores(infer(identity), device, parts)
            for n, value in values.items():
                means[role][n].append(float(value.mean()))
            if role == "fit" and i % 16 == 0:
                print(f"{cat}: robust location fit-normal check {i + 1}/48", flush=True)
    fit_means = {n: float(np.mean(v)) for n, v in means["fit"].items()}
    heldout = {role: {"fit_ratios": {n: float(np.mean(v) / fit_means[n]) for n, v in means[role].items()},
                      "ids": payload["roles"][cat][role]} for role in ("selection", "audit")}
    records, by_arm, replay = [], {n: [] for n in fit_means}, []
    old_rows = {r["id"]: r for r in old["records"]}
    for identity in payload["normal_order"][cat]:
        raw, native = maps(infer(identity), device, parts)
        ref = old_rows[identity]
        source = parent / ref["path"]
        assert hash_file(source) == ref["sha256"] and verified(source, ref["key"])
        with np.load(source, allow_pickle=False) as z:
            error = replay_error(raw["residual_z"], z["residual_z"])
        replay.append({"id": identity, "control_relative_rms": error})
        path = Path(directory) / cat / "validation" / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"policy": payload["identity"], "id": identity, "statistics": old["statistics"]["sha256"]})
        save_npz(path, raw, key)
        records.append({"id": identity, "native": list(native), "label": 0, "mask": None,
                        "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(path)})
        for n, a in raw.items():
            by_arm[n].append(a)
    p95 = {n: calibration(a, records) for n, a in by_arm.items()}
    p95_error = abs(p95["residual_z"] / old["p95"]["residual_z"] - 1)
    peak = torch.cuda.max_memory_allocated() / 2**30
    gate = payload["contract"]["normal_gate"]
    passed = (max(v for r in heldout.values() for v in r["fit_ratios"].values()) <= gate["maximum_heldout_fit_mean_score_ratio"]
              and max(r["control_relative_rms"] for r in replay) <= gate["normal_control_relative_rms_max"]
              and p95_error <= gate["control_p95_relative_error_max"] and peak <= gate["maximum_vram_gib"]
              and all(np.isfinite(v) and v > 0 for v in p95.values()))
    baseline.write_json(Path(directory) / cat / "normal.json", {"passed": bool(passed), "records": records, "p95": p95,
        "backend": backend, "weights_sha256": fit["sha256"], "statistics_source_sha256": old["statistics"]["sha256"],
        "fit_ids": payload["roles"][cat]["fit"], "fit_means": fit_means, "heldout": heldout, "normal_control_replay": replay,
        "control_p95_relative_error": p95_error, "gpu_fixture": fixture, "peak_vram_gib": peak, "optimizer_steps": 0, "public_rgb_opened": 0})
    baseline.results.commit()
    return {"passed": bool(passed)}


def public_compute(cat, payload, directory):
    import numpy as np
    import torch
    from modal_local_subspaces import replay_error

    from inspector.utils.hashing import hash_file

    assert all(read(Path(directory) / c / "normal.json")["passed"] for c in payload["contract"]["categories"])
    infer, backend, fit, _, _, _ = load_network(cat, payload)
    parent, source, fitted = parent_info(cat, payload)
    normal = read(Path(directory) / cat / "normal.json")
    assert backend == normal["backend"] and fit["sha256"] == normal["weights_sha256"]
    device, parts = to_device(fitted), payload["contract"]["parts"]
    replay = []
    for row in normal["records"][:2]:
        raw, _ = maps(infer(row["id"]), device, parts)
        path = Path(directory) / row["path"]
        assert hash_file(path) == row["sha256"] and verified(path, row["key"])
        with np.load(path, allow_pickle=False) as z:
            errors = {n: replay_error(a, z[n]) for n, a in raw.items()}
        assert max(errors.values()) <= 1e-5
        replay.append({"id": row["id"], "relative_rms": errors})
    rows = {r["id"]: r for r in read(parent / cat / "inference.json")["records"]}
    records = []
    torch.cuda.reset_peak_memory_stats()
    for i, identity in enumerate(payload["public_order"][cat]):
        raw, native = maps(infer(identity), device, parts)
        value = {n: (a / normal["p95"][n]).astype(np.float32) for n, a in raw.items()}
        path = Path(directory) / cat / "test_public" / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"policy": payload["identity"], "id": identity, "statistics": source["statistics"]["sha256"]})
        save_npz(path, value, key)
        assert rows[identity]["native"] == list(native)
        records.append({**rows[identity], "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(path)})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 40 == 0:
            print(f"{cat}: robust location public {i + 1}/{len(rows)}", flush=True)
    baseline.write_json(Path(directory) / cat / "inference.json", {"records": records, "backend": backend,
        "weights_sha256": fit["sha256"], "frozen_normal_replay": replay, "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30, "optimizer_steps": 0})
    baseline.results.commit()
    return {"passed": True}


def replay_compute(cat, payload, directory):
    import cv2
    from modal_pca_native_fusion import accumulators, add_scores, finish

    cv2.setNumThreads(4)
    records, load = records_loader(cat, payload, directory, ("residual_z",))
    acc = accumulators(records)
    expected_gt = {r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"}
    for row in records:
        add_scores(acc, load(row)["residual_z"], row, expected_gt)
    metrics = finish(acc)
    expected = payload["parent_r37"]["metrics"][cat]["aupro_005"]["residual_z"]
    errors = {s: abs(metrics[s] - expected[s]) for s in ("all", "regular", "shift")}
    result = {"passed": max(errors.values()) <= 1e-10, "aupro_005": metrics, "absolute_errors": errors, "candidate_gt_scoring_opened": False}
    baseline.write_json(Path(directory) / cat / "replay.json", result)
    baseline.results.commit()
    return result


def score_compute(cat, payload, directory):
    from modal_round9_score import score_records

    assert all(read(Path(directory) / c / "replay.json")["passed"] for c in payload["contract"]["categories"])
    records, load = records_loader(cat, payload, directory, ("robust_location",))
    result = score_records(records, ("robust_location",), load, payload, cat)
    parent = payload["parent_r37"]["metrics"][cat]
    result["aupro_005"].update({n: parent["aupro_005"][n] for n in ("residual_z", "cosine", "mean", "anchor64_s0")})
    result["geometry_exposure"] = parent["geometry_exposure"]
    baseline.write_json(Path(directory) / cat / "evaluation.json", result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=120, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def preflight(payload, directory, hourly):
    return attempt(payload, directory, "preflight", 120, hourly, lambda: preflight_compute(payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=480, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-normal", 480, hourly, lambda: normal_compute(cat, payload, directory))


@app.function(gpu="H100!", cpu=4, memory=65536, timeout=480, volumes=baseline.mounts, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-public", 480, hourly, lambda: public_compute(cat, payload, directory))


@app.function(cpu=4, memory=16384, timeout=400, volumes=baseline.mounts, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def replay(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-replay", 400, hourly, lambda: replay_compute(cat, payload, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-score", 900, hourly, lambda: score_compute(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg, folder = payload["contract"], Path(directory)
    slots = [("controller", 18000, rates["controller"]), ("preflight", 120, rates["cpu"])]
    slots += [(c + "-" + s, sec, rates[rate]) for s, sec, rate in
              (("normal", 480, "gpu"), ("public", 480, "gpu"), ("replay", 400, "cpu"), ("score", 900, "cpu")) for c in cfg["categories"]]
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
        baseline.write_json(folder / "result.json", {"status": "completed", "phase": phase, "passed": False,
                            "public_evaluated": False, "production_promotion": False})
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
        if not all(r["passed"] for r in batch(normal, "normal", "gpu").values()):
            return stop("stopped_normal_gate")
        batch(public, "public", "gpu")
        if not all(r["passed"] for r in batch(replay, "replay", "cpu").values()):
            return stop("stopped_replay_gate")
        rows = batch(score, "score", "cpu")
        from modal_pca_native_fusion_report import decision

        gates = {}
        for name, control, rule in (("primary", "residual_z", "decision"), ("cosine", "cosine", "cosine_decision"), ("balanced_mean", "mean", "mean_decision")):
            pairs = {c: {"control": r["aupro_005"][control], "candidate": r["aupro_005"]["robust_location"]} for c, r in rows.items()}
            gates[name] = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg[rule]})
        passed = all(g["passes_fusion_pilot"] for g in gates.values())
        baseline.write_json(folder / "result.json", {"status": "completed", "passed": passed, "categories": rows, "gates": gates,
                            "public_evaluated": True, "production_promotion": False, "new_masks_scored": False})
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload()
    planned = (2040 * rates["gpu"] + 2870 * rates["cpu"] + 18030 * rates["controller"]) / 3600
    assert planned <= 3.3 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": 3.3}))
