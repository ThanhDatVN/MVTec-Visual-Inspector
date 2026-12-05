"""R48: normal-only calibration, exact dual replay, then one cached 2x2 screen."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_round7_common import attempt, reserve_slots
from modal_round10_fusion import inputs

STUDY = "round15-tail-calibration"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
CONFIG = "configs/experiments/modal/round15-tail-calibration-v1.json"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_payload():
    from report_round11 import closed

    if os.environ.get("MVI_MODAL_ACCOUNT") != "3":
        raise ValueError("use modal_env account3")
    root = baseline.REPO / "reports/studies/modal"
    old, payload = closed("round14-fusion")
    trained, _ = closed("round13-four-head-screen")
    if old["unresolved_started_reservations"] or trained["unresolved_started_reservations"]:
        raise ValueError("parent exposure unresolved")
    cfg = read(baseline.REPO / CONFIG)
    if cfg["budget_usd"] != .5 or cfg["account"] != 3 or cfg["categories"] != ["sheet_metal", "wallplugs"]:
        raise ValueError("unregistered envelope")
    if cfg["execution"] != {"normal_seconds": 200, "replay_seconds": 500, "score_seconds": 1000, "controller_seconds": 7200, "retries": 0}:
        raise ValueError("timeout contract differs from worker slots")
    pca = root / "round9-layer-controls"
    mining = root / "round13-four-head-screen"
    pca_launch = read(pca / "launch.json")
    payload.update(contract=cfg, expected_mining_f7={c: r["candidate"] for c, r in old["result"]["categories"].items()},
                   calibration_sources={
                       "pca": {"directory": pca_launch["remote_directory"], "field": "anchor64_s0",
                               "normal_sha256": {c: sha(pca / c / "normal.json") for c in cfg["categories"]}},
                       "mining": {**payload["mean_source"], "field": "mean_hm",
                                  "normal_sha256": {c: sha(mining / c / "normal.json") for c in cfg["categories"]}}},
                   parent_result_sha256=sha(root / "round14-fusion/result.json"))
    names = set(payload["sources"]) | {"modal_round15_calibration.py", "modal_tail_calibration.py", "modal_pca_native_fusion_report.py"}
    payload["sources"] = {n: sha(baseline.REPO / "scripts" / n) for n in sorted(names)}
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if gross + cfg["budget_usd"] + 2 > 25:
        raise ValueError("gross + new envelope + reserve exceeds account main cap")
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    if any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-")):
        raise ValueError("another MVI task remains active")
    live = workspace.billing.rates()
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    return payload, rates, {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"],
                            "main_cap_usd": 25, "legacy_and_unmetered_reserve_usd": 2,
                            "scope": "No GPU, new teacher query, mask, weight search or private submission"}


def checked_array(root, row, field):
    import numpy as np

    from inspector.utils.hashing import hash_file

    path = root / row["path"]
    if hash_file(path) != row["sha256"] or not verified(path, row["key"]):
        raise ValueError("supplier shard identity mismatch")
    with np.load(path, allow_pickle=False) as arrays:
        value = arrays[field].copy()
    if value.dtype != np.float32 or value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("invalid frozen supplier map")
    return value


def calibrate(cat, payload, directory):
    import cv2
    import numpy as np
    from modal_tail_calibration import normal_tail

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    result, identities = {}, {}
    for name in ("pca", "mining"):
        source = payload["calibration_sources"][name]
        root = Path("/results" + source["directory"])
        path = root / cat / "normal.json"
        if hash_file(path) != source["normal_sha256"][cat]:
            raise ValueError("normal receipt changed")
        normal = read(path)
        if not normal["passed"]:
            raise ValueError("parent normal gate failed")
        records = normal["records"]
        if [r["id"] for r in records] != payload["normal_order"][cat]:
            raise ValueError("normal identity/order changed")
        identities[name] = [{k: r[k] for k in ("id", "native", "label", "mask")} for r in records]

        def load(row, root=root, source=source, normal=normal, name=name):
            value = checked_array(root, row, source["field"])
            # Mining validation shards are raw; public shards already divide by this frozen P95.
            return (value / normal["p95"]["mean_hm"]).astype(np.float32) if name == "mining" else value

        result[name] = normal_tail(records, load)
        if abs(result[name]["q95"] - 1) > payload["contract"]["normal_gate"]["q95_absolute_error_from_one_max"]:
            raise ValueError("historical normalized P95 did not replay on native normals")
    if identities["pca"] != identities["mining"]:
        raise ValueError("suppliers do not use identical native validation originals")
    result.update(passed=True, normal_ids=payload["normal_order"][cat], public_arrays_opened=0,
                  public_gt_opened=0, new_teacher_inference=False)
    baseline.write_json(Path(directory) / cat / "normal.json", result)
    baseline.results.commit()
    return result


def compute(cat, mode, payload, directory):
    import cv2
    from modal_pca_native_fusion import accumulators, add_scores, finish
    from modal_tail_calibration import ARMS, SUBSETS, fusion

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    folder = Path(directory) / cat
    for c in payload["contract"]["categories"]:
        if not read(Path(directory) / c / "normal.json")["passed"]:
            raise ValueError("global normal barrier failed")
        if mode == "score" and not read(Path(directory) / c / "replay.json")["passed"]:
            raise ValueError("global dual-control replay barrier failed")
    normal = read(folder / "normal.json")
    records, load, expected = inputs(cat, payload)
    source = payload["calibration_sources"]["mining"]
    root = Path("/results" + source["directory"])
    receipt = root / cat / "inference.json"
    if hash_file(receipt) != source["metadata_sha256"][cat]:
        raise ValueError("mining public receipt changed")
    mining_rows = read(receipt)["records"]
    if [r["id"] for r in mining_rows] != [r["id"] for r in records]:
        raise ValueError("mining public originals/order mismatch")
    names = ARMS[:2] if mode == "replay" else ARMS
    acc = {n: accumulators(records) for n in names}
    support = {"quarter_pixels": 0, "b_active": 0, **{n + "_active": 0 for n in names}}
    for i, (row, mining_row) in enumerate(zip(records, mining_rows)):
        if any(row[k] != mining_row[k] for k in ("id", "native", "label", "mask")):
            raise ValueError("supplier metadata mismatch")
        base, pca = load(row)
        mining = checked_array(root, mining_row, source["field"])
        values = {"pca_current": fusion(base, pca), "mining_current": fusion(base, mining)}
        if mode == "score":
            values.update(pca_tail=fusion(base, pca, tail=normal["pca"]),
                          mining_tail=fusion(base, mining, tail=normal["mining"]))
        support["quarter_pixels"] += base.size
        support["b_active"] += int((base >= 1).sum())
        for name, value in values.items():
            support[name + "_active"] += int((value > base).sum())
            add_scores(acc[name], value, row, expected)
        if i % 40 == 0:
            print(f"{cat}/{mode}: {i + 1}/{len(records)}", flush=True)
    metrics = {n: finish(a) for n, a in acc.items()}
    errors = {n: {s: abs(metrics[n][s] - target[cat][s]) for s in SUBSETS}
              for n, target in (("pca_current", payload["expected_f7"]), ("mining_current", payload["expected_mining_f7"]))}
    if max(v for row in errors.values() for v in row.values()) > payload["contract"]["replay_metric_absolute_error_max"]:
        raise ValueError("historical F7 control replay failed")
    result = {"passed": True, "aupro_005": metrics, "absolute_errors": errors, "images": len(records),
              "public_ids": [r["id"] for r in records], "support_diagnostic": support,
              "new_teacher_inference": False, "public_rgb_opened": 0, "new_masks_scored": False,
              "tail_arms_scored": mode == "score"}
    baseline.write_json(folder / ("replay.json" if mode == "replay" else "evaluation.json"), result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=200, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal_worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-normal", 200, hourly, lambda: calibrate(cat, payload, directory))


@app.function(cpu=4, memory=16384, timeout=500, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def replay_worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-replay", 500, hourly, lambda: compute(cat, "replay", payload, directory))


@app.function(cpu=4, memory=16384, timeout=1000, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def score_worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-score", 1000, hourly, lambda: compute(cat, "score", payload, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    from modal_tail_calibration import factorial_gates

    cfg, folder = payload["contract"], Path(directory)
    slots = [("controller", 7200, rates["controller"])]
    for mode, seconds in (("normal", 200), ("replay", 500), ("score", 1000)):
        slots += [(c + "-" + mode, seconds, rates["cpu"]) for c in cfg["categories"]]
    reserve_slots(payload, directory, slots)
    status, calls = {"status": "running", "phase": "normal"}, {}

    def persist():
        baseline.write_json(folder / "status.json", status)
        baseline.write_json(folder / "calls.json", calls)
        baseline.results.commit()

    try:
        for mode, fn in (("normal", normal_worker), ("replay", replay_worker), ("score", score_worker)):
            status["phase"] = mode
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
        gate = factorial_gates(rows, cfg, normal_passed=True, replay_passed=True)
        result = {"status": "completed", "categories": rows, **gate, "public_evaluated": True,
                  "production_promotion": False, "new_masks_scored": False, "private_submission": False}
        baseline.write_json(folder / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main(dry_run: bool = True):
    payload, rates, audit = make_payload()
    planned = (3580 * rates["cpu"] + 7230 * rates["controller"]) / 3600
    if planned > payload["contract"]["budget_usd"] or (ROOT / "launch.json").exists():
        raise ValueError("envelope exceeded or study already launched")
    if dry_run:
        print(json.dumps({"dry_run": True, "planned_usd": planned, "budget_guard": audit, "reservation_created": False}))
        return
    protocol = [CONFIG, "docs/23-calibration-and-category-expansion.md", "scripts/modal_tail_calibration.py", "scripts/modal_round15_calibration.py"]
    for name in protocol:
        committed = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=baseline.REPO)
        if committed.replace(b"\r\n", b"\n") != (baseline.REPO / name).read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("protocol must be committed before execution: " + name)
    payload["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=baseline.REPO, text=True).strip()
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
