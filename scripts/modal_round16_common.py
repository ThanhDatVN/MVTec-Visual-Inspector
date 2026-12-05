"""Account4 public extension, immutable normal roles and bounded staged launches."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_extension_protocol import normal_roles
from modal_head_common import fingerprint
from modal_round14_common import read, reserve, sha

STUDIES = baseline.REPO / "reports/studies/modal"
CATEGORIES = ["can", "fabric", "fruit_jelly", "rice", "vial", "walnuts"]


def closed(study):
    from report_round11 import closed as checked

    stage, payload = checked(study)
    if stage["unresolved_started_reservations"] or not stage["result"]["passed"]:
        raise ValueError("parent not passed/closed/audited")
    return stage, payload


def payload_for(study):
    if os.environ.get("MVI_MODAL_ACCOUNT") != "4":
        raise ValueError("use account4")
    closed("round15-tail-calibration")
    cfg = read(baseline.REPO / "configs/experiments/modal" / (study + "-v1.json"))
    if cfg["categories"] != CATEGORIES or cfg["account"] != 4:
        raise ValueError("unregistered category order/account")
    historical = read(STUDIES / "round3-eight/launch.json")["payload"]
    seed = read(STUDIES / "round13-four-head-screen/launch.json")["payload"]
    assets = read(STUDIES / "round16-assets/transfer.json")
    ids = {c: historical["normal_ids"][c] for c in CATEGORIES}
    roles = {c: normal_roles(v, c) for c, v in ids.items()}
    manifests, normals, public = {}, {}, {}
    for cat in CATEGORIES:
        original = historical["manifests"][cat]
        rows = [r for r in original["entries"] if r["split"] != "train" or r["id"] in ids[cat]]
        if any(r["split"] not in ("train", "validation", "test_public") for r in rows):
            raise ValueError("private entry in public stage")
        manifests[cat] = {"entries": rows, "original_manifest_hash": original["manifest_hash"]}
        normals[cat] = [r["id"] for r in rows if r["split"] == "validation"]
        public[cat] = [r["id"] for r in read(STUDIES / "round3-eight" / cat / "evaluation.json")["records"]]
        if len(ids[cat]) != len(set(ids[cat])) or len(ids[cat]) != 64:
            raise ValueError("exact64 unique training normals required")
    backend = read(STUDIES / "round13-four-head-screen/sheet_metal/normal.json")["backend"]
    prepared = read(STUDIES / "round14-warm/result.json")["prepared"].copy()
    prepared["checkpoint"] = "/cache/hf/hub/blobs/15/" + prepared["resolved_blob_name"]
    names = set(seed["sources"]) | {"modal_round16_common.py", "modal_round16_assets.py", "modal_round16_prepare.py", "modal_round16_profile.py", "modal_round14_common.py", "modal_extension_protocol.py"}
    p = {"contract": cfg, "prepared": prepared, "assets": assets, "normal_ids": ids, "roles": roles,
         "manifests": manifests, "normal_order": normals, "public_order": public,
         "data_root": "/data/round16-public", "decoder": seed["decoder"],
         "design": {"hard_fraction": .8, "easy_gradient": .1},
         "frozen_r33": {"config": {"teacher_layers": seed["frozen_r33"]["config"]["teacher_layers"]}},
         "pca_reference": {"categories": {c: {"backend": backend} for c in CATEGORIES}},
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in sorted(names)}}
    if study != "round16-public-warm":
        stage, _ = closed("round16-public-warm")
        p["warm"] = {"directory": read(STUDIES / "round16-public-warm/launch.json")["remote_directory"],
                     "result_sha256": sha(STUDIES / "round16-public-warm/result.json")}
        assert stage["result"]["prepared"]["sha256"] == prepared["sha256"]
    p["identity"] = fingerprint(p)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    future = .5 + 4 + 4.5 + 8.5 if study == "round16-public-warm" else 4 + 4.5 + 8.5
    if gross + future + 2 > 25:
        raise ValueError("full prospective extension envelopes exceed account main cap")
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    if any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-")):
        raise ValueError("another MVI task remains")
    live = workspace.billing.rates()
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "gpu": float(live["gpu_hour_cost_h100"]) + 4 * float(live["cpu_hour_cost"]) + 64 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    return p, rates, {"account": 4, "gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"],
                       "prospective_envelopes_usd": future, "reserve_usd": 2, "main_cap_usd": 25}


def run_pipeline(p, directory, rates, worker, stage_name, gpu):
    cfg = p["contract"]
    seconds = cfg["execution"]["worker_seconds"]
    cats = cfg["categories"] if gpu else ["prepare"]
    slots = [("controller", cfg["execution"]["controller_seconds"], rates["controller"])]
    slots += [(c + "-" + stage_name, seconds, rates["gpu" if gpu else "cpu"]) for c in cats]
    reserve(p, directory, slots)
    status, calls = {"status": "running", "phase": stage_name}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    try:
        rows = {}
        # Lock the declared category order, with at most two in flight.
        for start in range(0, len(cats), 2):
            jobs = {c: worker.spawn(c, p, directory, rates["gpu" if gpu else "cpu"]) for c in cats[start:start + 2]}
            calls.update({c + "-" + stage_name: j.object_id for c, j in jobs.items()})
            persist()
            errors = []
            for cat, job in jobs.items():
                try:
                    rows[cat] = job.get()
                except Exception as exc:
                    errors.append(cat + ":" + str(exc)[:500])
            baseline.results.reload()
            if errors:
                raise RuntimeError("; ".join(errors))
            if not all(r["passed"] for r in rows.values()):
                break
        result = {"passed": len(rows) == len(cats) and all(r["passed"] for r in rows.values()), "categories": rows,
                  "public_evaluated": False, "private_submission": False, "production_promotion": False}
        if not gpu:
            result["prepared"] = rows["prepare"]["prepared"]
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1500])
    persist()
    return status


def launch(study, pipeline, gpu):
    p, rates, audit = payload_for(study)
    cfg = p["contract"]
    count = len(cfg["categories"]) if gpu else 1
    planned = (count * (cfg["execution"]["worker_seconds"] + 30) * rates["gpu" if gpu else "cpu"]
               + (cfg["execution"]["controller_seconds"] + 30) * rates["controller"]) / 3600
    if planned > cfg["budget_usd"] or (STUDIES / study / "launch.json").exists():
        raise ValueError("budget exceeded or study already launched")
    for name in ("docs/24-research-to-submission.md", "configs/experiments/modal/" + study + "-v1.json"):
        old = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=baseline.REPO)
        if old.replace(b"\r\n", b"\n") != (baseline.REPO / name).read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("protocol is not committed")
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=baseline.REPO, text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(STUDIES / study / "launch.json", {"remote_directory": directory.removeprefix("/results"),
                        "call_id": job.object_id, "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "cap_usd": cfg["budget_usd"]}))
