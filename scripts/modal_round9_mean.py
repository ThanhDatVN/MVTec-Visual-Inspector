"""Conditional R35: one fixed equal-weight cached PCA combination, normal calibrated."""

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
from modal_round7_nn import calibration
from modal_round9_score import score_records

STUDY = "round9-fixed-mean"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-round9-fixed-mean", image=baseline.image)


def make_payload():
    if os.environ.get("MVI_MODAL_ACCOUNT") != "3":
        raise ValueError("use selected account3")
    parent = baseline.REPO / "reports/studies/modal/round9-layer-controls"
    launch = json.loads((parent / "launch.json").read_text())
    final = json.loads((parent / "final-billing-and-apps.json").read_text())
    result = json.loads((parent / "result.json").read_text())
    assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
    assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    assert result["public_evaluated"] and not result["passed"]
    cfg = json.loads((baseline.REPO / "configs/experiments/modal/round9-fixed-mean-v1.json").read_text())
    assert cfg["budget_usd"] == 0.25
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    assert gross + cfg["budget_usd"] + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    live = workspace.billing.rates()
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": 0.125 * float(live["cpu_hour_cost"]) + 0.5 * float(live["mem_gib_hour_cost"])}
    payload = launch["payload"]
    payload["sources"]["modal_round9_mean.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    payload.update(contract=cfg, parent_r34={
        "directory": launch["remote_directory"], "result_sha256": hashlib.sha256((parent / "result.json").read_bytes()).hexdigest(),
        "metadata_sha256": {c: {n: hashlib.sha256((parent / c / n).read_bytes()).hexdigest() for n in ("normal.json", "inference.json")}
                            for c in cfg["categories"]}, "metrics": result["categories"],
    })
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    audit = {"gross_before_usd": gross, "new_cap_usd": 0.25, "legacy_and_unmetered_reserve_usd": 2,
             "main_cap_usd": 25, "activation": "R34 quality gate failed, app stopped, receipts verified",
             "legacy_exposure_preserved": launch["budget_guard"]["legacy_unmatched_or_unclassified_envelopes"]}
    return payload, rates, audit


def compute(cat, payload, directory):
    import numpy as np

    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    parent = Path("/results" + payload["parent_r34"]["directory"])
    if hash_file(parent / "result.json") != payload["parent_r34"]["result_sha256"]:
        raise ValueError("R34 result changed")
    metadata = {}
    for name, digest in payload["parent_r34"]["metadata_sha256"][cat].items():
        path = parent / cat / name
        if hash_file(path) != digest:
            raise ValueError("R34 input metadata changed")
        metadata[name] = json.loads(path.read_text())
    names = ("late48_s4", "group48_s4", "anchor64_s0")

    def load_input(row):
        path = parent / row["path"]
        if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
            raise ValueError("R34 cached input changed")
        with np.load(path, allow_pickle=False) as z:
            return {n: z[n].copy() for n in names}

    normal_rows = metadata["normal.json"]["records"]
    assert [r["id"] for r in normal_rows] == payload["normal_order"][cat]
    normal_maps = []
    for row in normal_rows:
        if row["label"]:
            raise ValueError("calibration must be normal")
        maps = load_input(row)
        normal_maps.append(((maps["late48_s4"] + maps["group48_s4"]) * 0.5).astype(np.float32))
    scale = calibration(normal_maps, normal_rows)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid fixed-mean normal scale")
    folder = Path(directory) / cat
    baseline.write_json(folder / "normal.json", {"passed": True, "mean_p95": scale,
                        "normal_ids": [r["id"] for r in normal_rows], "test_images_opened": 0})
    records = []
    old = {r["id"]: r for r in metadata["inference.json"]["records"]}
    assert list(old) == payload["public_order"][cat]
    for identity, row in old.items():
        maps = load_input(row)
        candidate = (((maps["late48_s4"] + maps["group48_s4"]) * 0.5) / scale).astype(np.float32)
        path = folder / "test_public" / (fingerprint(identity)[:24] + ".npz")
        key = fingerprint({"source_sha": row["sha256"], "scale": scale, "policy": payload["identity"]})
        save_npz(path, {"mean": candidate}, key)
        records.append({**row, "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(path)})
    baseline.results.commit()

    def load(row):
        path = Path(directory) / row["path"]
        if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
            raise ValueError("fixed-mean artifact changed")
        with np.load(path, allow_pickle=False) as z:
            candidate = z["mean"].copy()
        return {**load_input(old[row["id"]]), "mean": candidate}

    result = score_records(records, (*names, "mean"), load, payload, cat)
    expected = payload["parent_r34"]["metrics"][cat]["aupro_005"]
    errors = {n: {s: abs(result["aupro_005"][n][s] - expected[n][s]) for s in ("all", "regular", "shift")} for n in names}
    if max(v for d in errors.values() for v in d.values()) > 1e-10:
        raise ValueError("fixed-mean source control replay failed")
    result.update(mean_p95=scale, control_replay_errors=errors, new_teacher_inference=False,
                  geometry_exposure=payload["parent_r34"]["metrics"][cat]["geometry_exposure"])
    baseline.write_json(folder / "evaluation.json", result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-mean", 900, hourly, lambda: compute(cat, payload, directory))


@app.function(cpu=0.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg, folder = payload["contract"], Path(directory)
    reserve_slots(payload, directory, [("controller", 7200, rates["controller"])] +
                  [(c + "-mean", 900, rates["cpu"]) for c in cfg["categories"]])
    status, calls = {"status": "running", "phase": "mean"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    try:
        jobs = {c: worker.spawn(c, payload, directory, rates["cpu"]) for c in cfg["categories"]}
        calls.update({c + "-mean": j.object_id for c, j in jobs.items()})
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
        from modal_pca_native_fusion_report import decision

        pairs = {c: {"control": r["aupro_005"]["late48_s4"], "candidate": r["aupro_005"]["mean"]} for c, r in rows.items()}
        primary = decision({"replay_passed": True, "categories": pairs}, cfg)
        pairs = {c: {"control": r["aupro_005"]["anchor64_s0"], "candidate": r["aupro_005"]["mean"]} for c, r in rows.items()}
        anchor = decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg["anchor_decision"]})
        passed = primary["passes_fusion_pilot"] and anchor["passes_fusion_pilot"]
        result = {"status": "completed", "passed": passed, "public_evaluated": True, "categories": rows,
                  "primary_gate": primary, "pca_anchor_gate": anchor, "production_promotion": False,
                  "fusion_scope": "One fixed equal-weight same-encoder PCA combination; no new RGB inference or masks"}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=passed)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload()
    planned = (1860 * rates["cpu"] + 7230 * rates["controller"]) / 3600
    if planned > 0.25 or (ROOT / "launch.json").exists():
        raise ValueError("existing launch or mean cap exceeded")
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                         "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": 0.25}))
