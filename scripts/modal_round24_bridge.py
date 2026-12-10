"""Move pinned fitted bundles directly into private owner volumes, without new inference."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_pilot import cache
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-round24-fitted-bridge", image=baseline.image)


def compute(p, grants, directory):
    from modal_bundle_io import download_scoped, unpack_indexed

    folder = Path(directory) / "downloads"
    asyncio.run(download_scoped(p["files"], grants, folder))
    bundles = {}
    for row in p["files"]:
        path = folder / row["filename"]
        if row["lane"] == "checkpoint":
            target = Path("/cache") / row["filename"]
            if not target.is_file() or sha(target) != row["sha256"]:
                shutil.copyfile(path, target)
            assert target.stat().st_size == row["bytes"] and sha(target) == row["sha256"]
            bundles["checkpoint"] = {"checkpoint": str(target), "sha256": row["sha256"], "bytes": row["bytes"],
                                     "resolved_blob_name": row["filename"]}
        else:
            out = Path(directory) / "bundles" / row["lane"]
            index = unpack_indexed(path, out, row["index_sha256"])
            assert index["destination_account"] == p["contract"]["account"] and not index["private_rgb_opened"] and not index["new_fit"]
            bundles[row["lane"]] = {"directory": str(out), "index_sha256": row["index_sha256"]}
            if row["lane"] == "classic":
                for item in index["global_files"]:
                    source = out / item["path"]
                    target = Path("/cache") / item["path"].removeprefix("cache/")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    assert sha(target) == item["sha256"]
    cache.commit()
    baseline.results.commit()
    return {"passed": True, "bundles": bundles, "signed_urls_published": False,
            "account_credentials_transferred": False, "private_rgb_opened": 0, "new_fit": False}


@app.function(cpu=4, memory=8192, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, grants, directory, hourly):
    return attempt(p, directory, "bridge", 2400, hourly, lambda: compute(p, grants, directory))


@app.function(cpu=.125, memory=512, timeout=5400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, grants, directory, rates):
    baseline.results.reload()
    slots = [("controller", 5400, rates["controller"]), ("bridge", 2400, rates["cpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=5400,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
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
def main(lane: str):
    assert lane in ("classic", "teacher")
    name = "configs/experiments/modal/round24-" + lane + "-bridge-v1.json"
    cfg = read(baseline.REPO / name)
    account, study = cfg["account"], "round24-" + lane + "-bridge"
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    paths = [baseline.REPO / "artifacts/modal/full-transfer" / (n + "-grants.json") for n in (["classic"] if lane == "classic" else ["pca", "hm"])]
    grants = {"files": [r for path in paths for r in read(path)["files"]]}
    p = {"contract": cfg, "files": [{k: v for k, v in r.items() if k not in ("blocks", "remote", "volume")} for r in grants["files"]],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round24_bridge.py", "modal_bundle_io.py", "modal_durable_control.py",
                     "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["parent_full_envelope_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 8 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (2430 * rates["cpu"] + 5430 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.spawn(p, grants, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "full_envelope_usd": cfg["parent_full_envelope_usd"],
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    for path in paths:
        path.unlink()
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned, "scoped_urls_recorded": False}))
