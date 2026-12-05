"""Transfer public archive bytes directly between owner workspaces, using scoped grants."""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round14_common import attempt, read, reserve, sha

STUDY = "round16-reference-bridge"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, grants):
    folder = Path("/results" + p["target_directory"])
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(block):
        try:
            with urllib.request.urlopen(block["url"], timeout=90) as response:
                body = response.read()
        except Exception as exc:
            raise RuntimeError("Scoped block download failed: " + type(exc).__name__) from None
        assert len(body) <= block["bytes"]
        return body.ljust(block["bytes"], b"\0")

    for row, public in zip(grants["files"], p["files"]):
        assert row["filename"] == public["filename"] and row["sha256"] == public["sha256"]
        path = folder / public["filename"]
        assert path.parent == folder
        if not path.exists() or sha(path) != public["sha256"]:
            temporary = path.with_name(path.name + ".partial")
            with temporary.open("wb") as stream, ThreadPoolExecutor(max_workers=8) as pool:
                for block in pool.map(fetch, row["blocks"]):
                    stream.write(block)
            assert temporary.stat().st_size == public["bytes"] and sha(temporary) == public["sha256"]
            temporary.replace(path)
        print(public["filename"] + ": SHA verified", flush=True)
    baseline.results.commit()
    archives = [{"category": row["category"], "filename": row["filename"], "bytes": row["bytes"], "sha256": row["sha256"]}
                for row in p["files"] if row["filename"].endswith(".tar")]
    return {"passed": True, "remote_directory": p["target_directory"], "archives": archives,
            "reference_sha256": p["files"][-1]["sha256"], "signed_urls_published": False, "account_credentials_transferred": False}


@app.function(cpu=4, memory=16384, timeout=1200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, grants, directory, hourly):
    return attempt(p, directory, "bridge", 1200, hourly, lambda: compute(p, grants))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, grants, directory, rates):
    reserve(p, directory, [("controller", 7200, rates["controller"]), ("bridge", 1200, rates["cpu"])])
    status = {"status": "running", "phase": "bridge"}
    try:
        job = worker.spawn(p, grants, directory, rates["cpu"])
        baseline.write_json(Path(directory) / "calls.json", {"bridge": job.object_id})
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()
        result = job.get()
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:500])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    path = baseline.REPO / "artifacts/modal/round16-reference/scoped-blocks.json"
    grants = read(path)
    cfg = read(baseline.REPO / "configs/experiments/modal/round16-reference-bridge-v1.json")
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + 4.5 + 9.25 + .15 + 2 <= 25
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    files = [{k: r[k] for k in ("filename", "sha256", "bytes", *(["category"] if "category" in r else []))} for r in grants["files"]]
    p = {"contract": cfg, "files": files, "target_directory": "/round16-reference/" + files[-1]["sha256"][:20],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round16_bridge.py", "modal_round14_common.py", "modal_round2_common.py", "modal_head_common.py", "modal_baseline.py")}}
    p["identity"] = fingerprint(p)
    planned = (1230 * rates["cpu"] + 7230 * rates["controller"]) / 3600
    assert planned <= .15 and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round16-reference-bridge-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, grants, directory, rates)
    # Metadata keeps only hashes/paths, never scoped URLs or authentication material.
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": {"gross_before_usd": gross,
                        "new_cap_usd": .15, "reserve_usd": 2, "main_cap_usd": 25}})
    path.unlink()
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "scoped_urls_recorded": False}))
