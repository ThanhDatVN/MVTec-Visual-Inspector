"""Posthoc native GT/background score-change mass of the frozen R36 maps."""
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

STUDY = "round10-boost-diagnostic"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def read(path):
    return json.loads(path.read_text())


def make_payload():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    parent = baseline.REPO / "reports/studies/modal/round10-balanced-fusion"
    final = read(parent / "final-billing-and-apps.json")
    assert final["root_call"]["status"] == "completed" and not final["root_call"]["passed"]
    assert all(final["source_checks"].values()) and final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    old = read(parent / "launch.json")
    payload = old["payload"]
    cfg = read(baseline.REPO / "configs/experiments/modal/round10-boost-diagnostic-v1.json")
    assert cfg["budget_usd"] == .15
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    assert gross + .15 + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    live = workspace.billing.rates()
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    payload.update(contract=cfg, r36={"directory": old["remote_directory"],
                   "result_sha256": hashlib.sha256((parent / "result.json").read_bytes()).hexdigest(),
                   "inference_sha256": {c: hashlib.sha256((parent / c / "inference.json").read_bytes()).hexdigest() for c in cfg["categories"]}})
    payload["sources"]["modal_round10_diagnostic.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    return payload, rates, {"gross_before_usd": gross, "new_cap_usd": .15, "legacy_and_unmetered_reserve_usd": 2,
                           "main_cap_usd": 25, "legacy_exposure_preserved": old["budget_guard"]["legacy_exposure_preserved"]}


def compute(cat, payload, directory):
    import cv2
    import numpy as np
    from PIL import Image

    from inspector.models.base import postprocess_map
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    baseline.data.reload()
    source = Path("/results" + payload["r36"]["directory"])
    assert hash_file(source / "result.json") == payload["r36"]["result_sha256"]
    receipt = source / cat / "inference.json"
    assert hash_file(receipt) == payload["r36"]["inference_sha256"][cat]
    rows = read(receipt)["records"]
    assert [r["id"] for r in rows] == payload["public_order"][cat]
    expected = {r["id"]: r for r in payload["manifests"][cat]["entries"] if r["split"] == "test_public"}
    groups = {}

    def add(group, region, before, delta, select):
        target = groups.setdefault(group, {}).setdefault(region, {
            "pixels": 0, "increased_pixels": 0, "decreased_pixels": 0, "unchanged_pixels": 0,
            "before_score_sum": 0., "after_score_sum": 0., "signed_change_sum": 0.,
            "positive_change_sum": 0., "negative_change_magnitude_sum": 0.})
        old, change = before[select], delta[select]
        target["pixels"] += int(old.size)
        pos, neg = change > 0, change < 0
        target["increased_pixels"] += int(pos.sum())
        target["decreased_pixels"] += int(neg.sum())
        target["unchanged_pixels"] += int((change == 0).sum())
        target["before_score_sum"] += float(old.sum(dtype=np.float64))
        target["after_score_sum"] += float(old.sum(dtype=np.float64) + change.sum(dtype=np.float64))
        target["signed_change_sum"] += float(change.sum(dtype=np.float64))
        target["positive_change_sum"] += float(change[pos].sum(dtype=np.float64))
        target["negative_change_magnitude_sum"] -= float(change[neg].sum(dtype=np.float64))

    for i, row in enumerate(rows):
        path = source / row["path"]
        assert hash_file(path) == row["sha256"] and verified(path, row["key"])
        with np.load(path, allow_pickle=False) as z:
            before, after = z["control"].copy(), z["candidate"].copy()
        size = tuple(row["native"])
        before = postprocess_map(before, input_size=size, native_size=size, sigma=0.)
        after = postprocess_map(after, input_size=size, native_size=size, sigma=0.)
        assert np.isfinite(before).all() and np.isfinite(after).all()
        if row["mask"]:
            assert hash_file(Path(row["mask"])) == expected[row["id"]]["mask_sha256"]
            with Image.open(row["mask"]) as image:
                truth = np.asarray(image.convert("L")) > 0
            assert row["label"] and truth.any()
        else:
            assert not row["label"]
            truth = np.zeros((size[1], size[0]), bool)
        assert before.shape == after.shape == truth.shape
        delta = after.astype(np.float64) - before.astype(np.float64)
        label = "anomalous" if row["label"] else "normal"
        subset = "regular" if row["id"].endswith("_regular.png") else "shift"
        for group in (label + "_" + subset, label + "_all"):
            add(group, "background", before, delta, ~truth)
            if row["label"]:
                add(group, "gt", before, delta, truth)
        if i % 40 == 0:
            print(f"{cat}: native frozen score-change mass {i + 1}/{len(rows)}", flush=True)
    contrast = {}
    for name, regions in groups.items():
        for row in regions.values():
            assert row["pixels"] == row["increased_pixels"] + row["decreased_pixels"] + row["unchanged_pixels"]
            row["mean_signed_change"] = row["signed_change_sum"] / row["pixels"]
            row["mean_absolute_change"] = (row["positive_change_sum"] + row["negative_change_magnitude_sum"]) / row["pixels"]
        if "gt" in regions:
            contrast[name] = regions["gt"]["mean_signed_change"] - regions["background"]["mean_signed_change"]
    result = {"passed": True, "images": len(rows), "groups": groups, "delta_mean_gt_minus_bg": contrast,
              "new_predictions": 0, "new_metric_or_mask_gate": False, "scope": payload["contract"]["scope"]}
    baseline.write_json(Path(directory) / cat / "diagnostic.json", result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + "-diagnostic", 600, hourly, lambda: compute(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg = payload["contract"]
    reserve_slots(payload, directory, [("controller", 3600, rates["controller"])] + [(c + "-diagnostic", 600, rates["cpu"]) for c in cfg["categories"]])
    status = {"status": "running", "phase": "diagnostic"}
    try:
        jobs = {c: worker.spawn(c, payload, directory, rates["cpu"]) for c in cfg["categories"]}
        baseline.write_json(Path(directory) / "calls.json", {c + "-diagnostic": j.object_id for c, j in jobs.items()})
        baseline.results.commit()
        rows, errors = {}, []
        for cat, job in jobs.items():
            try:
                rows[cat] = job.get()
            except Exception as exc:
                errors.append(cat + ": " + str(exc)[:400])
        baseline.results.reload()
        if errors:
            raise RuntimeError("; ".join(errors))
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": rows, "production_promotion": False})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload()
    planned = (1260 * rates["cpu"] + 3630 * rates["controller"]) / 3600
    assert planned <= .15 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
