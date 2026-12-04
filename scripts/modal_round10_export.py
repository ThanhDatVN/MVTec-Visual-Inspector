"""Private B-only exact export of immutable R20 cached control maps."""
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
from modal_round4_common import attempt, reserve_slots

STUDY = "round10-b-export"
ROOT = baseline.REPO / "reports/studies/modal" / STUDY
app = modal.App("mvi-" + STUDY, image=baseline.image)


def make_payload():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    root = baseline.REPO / "reports/studies/modal/round3-eight"
    old = json.loads((root / "launch.json").read_text())
    final = json.loads((root / "final-billing-and-apps.json").read_text())
    assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
    assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    cfg = json.loads((baseline.REPO / "configs/experiments/modal/round10-b-export-v1.json").read_text())
    assert cfg["budget_usd"] == 0.1
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    assert gross + cfg["budget_usd"] + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    live = workspace.billing.rates()
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    names = ["modal_round10_export.py", "modal_round4_common.py", "modal_round2_common.py", "modal_head_common.py", "modal_baseline.py"]
    payload = {"contract": cfg, "reference_directory": old["remote_directory"],
               "reference_sha256": hashlib.sha256((root / "result.json").read_bytes()).hexdigest(),
               "evaluation_sha256": {c: hashlib.sha256((root / c / "evaluation.json").read_bytes()).hexdigest() for c in cfg["categories"]},
               "sources": {n: hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest() for n in names}}
    payload["identity"] = fingerprint(payload)
    return payload, rates, {"gross_before_usd": gross, "new_cap_usd": .1, "legacy_and_unmetered_reserve_usd": 2, "main_cap_usd": 25}


def compute(payload, directory):
    import numpy as np

    from inspector.utils.hashing import hash_file

    base = Path("/results" + payload["reference_directory"])
    assert hash_file(base / "result.json") == payload["reference_sha256"]
    manifest = {"source": "R20 B-only, original dtype and record order", "source_result_sha256": payload["reference_sha256"], "categories": {}}
    for cat in payload["contract"]["categories"]:
        source = base / cat / "evaluation.json"
        assert hash_file(source) == payload["evaluation_sha256"][cat]
        records = json.loads(source.read_text())["records"]
        output = []
        for row in records:
            old = base / row["path"]
            assert hash_file(old) == row["sha256"] and verified(old, row["key"])
            with np.load(old, allow_pickle=False) as z:
                b = z["control"].copy()
            assert b.ndim == 2 and np.isfinite(b).all()
            path = Path(directory) / cat / "test_public" / (fingerprint(row["id"])[:24] + ".npz")
            key = fingerprint({"source_sha256": row["sha256"], "policy": "B-only-v1"})
            save_npz(path, {"control": b}, key)
            with np.load(path, allow_pickle=False) as z:
                assert z["control"].dtype == b.dtype and np.array_equal(z["control"], b)
            output.append({k: row[k] for k in ("id", "native", "label")} | {
                "path": path.relative_to(Path(directory)).as_posix(), "key": key, "sha256": hash_file(path),
                "bytes": path.stat().st_size, "dtype": b.dtype.str, "shape": list(b.shape),
                "array_sha256": hashlib.sha256(b.tobytes(order="C")).hexdigest(), "original_npz_sha256": row["sha256"]})
        manifest["categories"][cat] = {"records": output, "bit_exact_readback": True}
        print(json.dumps({"exported": cat, "maps": len(output)}), flush=True)
    baseline.write_json(Path(directory) / "reference.json", manifest)
    baseline.results.commit()
    return {"passed": True, "maps": sum(len(r["records"]) for r in manifest["categories"].values())}


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(payload, directory, hourly):
    return attempt(payload, directory, "export", 600, hourly, lambda: compute(payload, directory))


@app.function(cpu=.125, memory=512, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    reserve_slots(payload, directory, [("controller", 1800, rates["controller"]), ("export", 600, rates["cpu"])])
    status = {"status": "running", "phase": "export"}
    try:
        job = worker.spawn(payload, directory, rates["cpu"])
        baseline.write_json(Path(directory) / "calls.json", {"export": job.object_id})
        baseline.results.commit()
        result = job.get()
        baseline.results.reload()
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = make_payload()
    planned = (630 * rates["cpu"] + 1830 * rates["controller"]) / 3600
    assert planned <= .1 and not (ROOT / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + payload["identity"][:20]
    job = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": payload, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
