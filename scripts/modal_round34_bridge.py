"""Retarget an immutable fitted PCA bundle to another explicitly owned workspace."""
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
STUDY = "round34-pca-bridge"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, grants, directory):
    from modal_round24_bridge import compute as frozen_copy

    assert p["contract"]["account"] == 2 and p["contract"]["original_bundle_destination"] == 5
    assert {r["lane"] for r in p["files"]} == {"pca", "checkpoint"}
    # Validate the unchanged index's original destination. Physical mounted volumes
    # belong to account2; this protocol explicitly records the owner-authorized copy.
    indexed = {**p, "contract": {**p["contract"], "account": 5}}
    result = frozen_copy(indexed, grants, directory)
    result.update(owner_account=2, original_bundle_destination=5, registered_owner_copy=True)
    return result


@app.function(cpu=4, memory=8192, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, grants, directory, hourly):
    return attempt(p, directory, "bridge", 2400, hourly, lambda: compute(p, grants, directory))


@app.function(cpu=.125, memory=512, timeout=5400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, grants, directory, rates):
    baseline.results.reload()
    slots = [("controller", 5400, rates["controller"]), ("bridge", 2400, rates["cpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=5400, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "bridge"}
    try:
        rows = control.run(["bridge"], key=str, spawn=lambda _: worker.spawn(p, grants, directory, rates["cpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining), worker_seconds=2400, width=1)
        baseline.results.reload()
        assert rows["bridge"]["passed"]
        baseline.write_json(Path(directory) / "result.json", rows["bridge"])
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:500])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "2"
    name = "configs/experiments/modal/round34-pca-bridge-v1.json"
    cfg = read(baseline.REPO / name)
    paths = [baseline.REPO / "artifacts/modal/full-transfer" / n for n in ("pca-grants.json", "split-checkpoint-grants.json")]
    grants = {"files": [row for path in paths for row in read(path)["files"]]}
    p = {"contract": cfg, "files": [{k: v for k, v in r.items() if k not in ("blocks", "remote", "volume")} for r in grants["files"]],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round34_bridge.py", "modal_round24_bridge.py", "modal_bundle_io.py",
                     "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_durable_control.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 8 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (2430 * rates["cpu"] + 5430 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, grants, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    for path in paths:
        path.unlink()
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "scoped_urls_recorded": False}))
