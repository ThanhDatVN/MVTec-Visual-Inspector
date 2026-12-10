"""Prepare an additional owned classic workspace without modifying immutable fitted bundles."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round57-classic-account4"
app = modal.App("mvi-" + STUDY, image=baseline.image)


@app.function(cpu=4, memory=8192, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(action, p, grants, directory, hourly):
    def compute():
        if action == "bridge":
            import asyncio

            from modal_local_blocks import download
            from modal_round24_bridge import compute as copy

            downloads = Path(directory) / "downloads"
            downloads.mkdir(parents=True, exist_ok=True)
            for row in p["files"]:
                grant = next(r for r in grants["files"] if r["filename"] == row["filename"])
                assert all(row[k] == grant[k] for k in ("filename", "sha256", "bytes"))
                # Reuse only complete original byte ranges; whole-file SHA is
                # still mandatory before the frozen extractor can see them.
                old = Path("/results" + p["failed_transfer_directory"]) / "downloads" / (row["filename"] + ".partial")
                if old.is_file():
                    prefix_bytes = old.stat().st_size
                    cache = downloads / ("blocks-" + row["sha256"][:24])
                    cache.mkdir(exist_ok=True)
                    with old.open("rb") as source:
                        for i, block in enumerate(grant["blocks"]):
                            if source.tell() + block["bytes"] > prefix_bytes:
                                break
                            target = cache / (str(i) + "-" + str(block["bytes"]) + ".block")
                            body = source.read(block["bytes"])
                            if not target.exists():
                                target.write_bytes(body)
                asyncio.run(download(row, grant, downloads))
            indexed = {**p, "contract": {**p["contract"], "account": 2}}
            result = copy(indexed, grants, directory)
            result.update(owner_account=4, original_bundle_destination=2, registered_owner_copy=True)
            baseline.write_json(Path(directory) / "bridge.json", result)
            baseline.results.commit()
            return result
        from modal_round40_private_data import fetch
        return fetch(action, p)
    seconds = 2400 if action == "bridge" else 1200
    return attempt(p, directory, action, seconds, hourly, compute)


@app.function(cpu=.125, memory=512, timeout=10000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, grants, directory, rates):
    baseline.results.reload()
    cats = p["contract"]["categories"]
    slots = [("controller", 10000, rates["controller"]), ("bridge", 2400, rates["cpu"])]
    slots += [(c, 1200, rates["cpu"]) for c in cats]
    control = DurableControl(directory, policy=p["identity"], seconds=10000,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "prepare_classic_owner"}
    try:
        def get(call, remaining):
            return modal.FunctionCall.from_id(call).get(timeout=remaining)
        bridge = control.run(["bridge"], key=str, spawn=lambda c: worker.with_options(timeout=2400).spawn(c, p, grants, directory, rates["cpu"]).object_id,
                             get=get, worker_seconds=2400, width=1)["bridge"]
        rows = control.run(cats, key=str, spawn=lambda c: worker.with_options(timeout=1200).spawn(c, p, {}, directory, rates["cpu"]).object_id,
                           get=get, worker_seconds=1200, width=2)
        assert bridge["passed"] and all(r["passed"] for r in rows.values()) and sum(r["images"] for r in rows.values()) == 4090
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "bundles": bridge["bundles"], "data_root": p["data_root"],
                            "images": 4090, "categories": rows, "private_features_computed": 0, "private_gt_opened": 0,
                            "registered_owner_copy": True, "owner_account": 3, "original_bundle_destination": 2})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:800])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    name = "configs/experiments/modal/round57-classic-account4-v1.json"
    cfg = read(baseline.REPO / name)
    from report_round11 import closed
    failed, _ = closed("round53-classic-account4")
    assert failed["receipt"]["root_call"]["status"] == "failed"
    source = read(ROOT / "round40-private-data-account2/launch.json")["payload"]
    grant_path = baseline.REPO / "artifacts/modal/full-transfer/classic-grants.json"
    grants = read(grant_path)
    assert {r["lane"] for r in grants["files"]} == {"classic"}
    p = {"contract": cfg, "records": source["records"], "urls": source["urls"], "data_root": source["data_root"],
         "failed_transfer_directory": read(ROOT / "round53-classic-account4/launch.json")["remote_directory"],
         "files": [{k: v for k, v in r.items() if k not in ("blocks", "remote", "volume")} for r in grants["files"]],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round57_classic_recovery.py", "modal_round24_bridge.py", "modal_bundle_io.py",
                     "modal_round40_private_data.py", "modal_private_data.py", "modal_public_data.py", "modal_local_blocks.py", "modal_full_common.py", "modal_round2_common.py",
                     "modal_round14_common.py", "modal_durable_control.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + cfg["future_compute_hold_usd"] + cfg["egress_hold_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 8 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (12270 * rates["cpu"] + 10030 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, grants, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"],
                                         "future_compute_hold_usd": cfg["future_compute_hold_usd"], "egress_hold_usd": cfg["egress_hold_usd"],
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    grant_path.unlink()
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "scoped_urls_recorded": False}))
