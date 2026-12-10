"""Bring exact historical public composition references to the shadow-scoring owner."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_bundle_io import safe_relative
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-round29-golden-bridge", image=baseline.image)


def compute(p, grants, directory):
    from modal_bundle_io import download_scoped

    folder = Path(directory) / "downloads"
    asyncio.run(download_scoped(p["files"], grants, folder))
    source = next(r for r in p["files"] if r["filename"] == "reference.source")
    assert sha(folder / source["filename"]) == source["sha256"]
    ref = read(folder / source["filename"])
    out = Path(directory) / "extracted"
    selected = {r["path"]: r for r in ref["files"] if "/banks/" not in r["path"]}
    for row in p["files"]:
        if not row["filename"].endswith(".tar"):
            continue
        expected = {name: item for name, item in selected.items() if name.startswith(row["category"] + "/")}
        with tarfile.open(folder / row["filename"]) as tar:
            members = tar.getmembers()
            assert len(members) == len(expected) and {m.name for m in members} == set(expected)
            assert all(m.isfile() and m.size == expected[m.name]["bytes"] for m in members)
            for member in members:
                rel = safe_relative(member.name)
                assert rel.parts[1] in ("validation", "test_public", "masks")
            tar.extractall(out, filter="data")
        assert all(sha(out / name) == item["sha256"] for name, item in expected.items())
    baseline.results.commit()
    return {"passed": True, "directory": str(out), "reference_path": str(folder / "reference.source"),
            "reference_sha256": source["sha256"], "private_rgb_opened": 0, "signed_urls_published": False}


@app.function(cpu=4, memory=8192, timeout=1200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, grants, directory, hourly):
    return attempt(p, directory, "bridge", 1200, hourly, lambda: compute(p, grants, directory))


@app.function(cpu=.125, memory=512, timeout=5400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, grants, directory, rates):
    baseline.results.reload()
    slots = [("controller", 5400, rates["controller"]), ("bridge", 1200, rates["cpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=5400,
                             reserve=lambda: reserve(p, directory, slots), commit=baseline.results.commit,
                             verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "bridge"}
    try:
        rows = control.run(["bridge"], key=str, spawn=lambda _: worker.spawn(p, grants, directory, rates["cpu"]).object_id,
                           get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining),
                           worker_seconds=1200, width=1)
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
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    study, name = "round29-golden-bridge", "configs/experiments/modal/round29-golden-bridge-v1.json"
    cfg = read(baseline.REPO / name)
    path = baseline.REPO / "artifacts/modal/full-transfer/golden-grants.json"
    grants = read(path)
    p = {"contract": cfg, "files": [{k: v for k, v in r.items() if k not in ("blocks", "remote")} for r in grants["files"]],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round29_golden.py", "modal_bundle_io.py", "modal_full_common.py",
                     "modal_round2_common.py", "modal_round14_common.py", "modal_durable_control.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 8 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (1230 * rates["cpu"] + 5430 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.spawn(p, grants, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    path.unlink()
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned, "scoped_urls_recorded": False}))
