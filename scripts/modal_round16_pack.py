"""Bundle public cache files on source to avoid thousands of per-file RPCs."""
from __future__ import annotations

import json
import os
import subprocess
import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round4_common import attempt, reserve_slots
from modal_round14_common import read, sha

STUDY = "round16-reference-pack"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, directory):
    source = Path("/results" + p["reference_directory"])
    assert sha(source / "reference.json") == p["reference_sha256"]
    reference = read(source / "reference.json")
    archives = []
    for cat in p["contract"]["categories"]:
        rows = [r for r in reference["files"] if r["path"].startswith(cat + "/") and "/banks/" not in r["path"]]
        assert len(rows) == len({r["path"] for r in rows})
        path = Path(directory) / (cat + ".tar")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path, "w") as tar:
            for row in rows:
                assert sha(source / row["path"]) == row["sha256"]
                tar.add(source / row["path"], arcname=row["path"], recursive=False)
        archives.append({"category": cat, "path": path.name, "bytes": path.stat().st_size, "sha256": sha(path)})
        print(cat + ": public reference packed", flush=True)
    return {"passed": True, "archives": archives, "reference_directory": p["reference_directory"],
            "reference_sha256": p["reference_sha256"], "total_archive_bytes": sum(r["bytes"] for r in archives)}


@app.function(cpu=2, memory=4096, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "pack", 600, hourly, lambda: compute(p, directory))


@app.function(cpu=.125, memory=512, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    reserve_slots(p, directory, [("controller", 2400, rates["controller"]), ("pack", 600, rates["cpu"])])
    status = {"status": "running", "phase": "pack"}
    try:
        job = worker.spawn(p, directory, rates["cpu"])
        baseline.write_json(Path(directory) / "calls.json", {"pack": job.object_id})
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()
        result = job.get()
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1500])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    stage, _ = closed("round16-reference-recovery")
    assert stage["result"]["passed"]
    cfg = read(baseline.REPO / "configs/experiments/modal/round16-reference-pack-v1.json")
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + .04 + .2 + 2 <= 25
    rates = {"cpu": 2 * float(live["cpu_hour_cost"]) + 4 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    raw = Path("artifacts/modal/round16-reference/reference.json")
    p = {"contract": cfg, "reference_directory": stage["result"]["reference_directory"], "reference_sha256": sha(raw),
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round16_pack.py", "modal_round4_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")}}
    p["identity"] = fingerprint(p)
    planned = (630 * rates["cpu"] + 2430 * rates["controller"]) / 3600
    assert planned <= .04 and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round16-reference-pack-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": {"gross_before_usd": gross,
                        "new_cap_usd": .04, "transfer_cap_usd": .2, "reserve_usd": 2, "main_cap_usd": 25}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
