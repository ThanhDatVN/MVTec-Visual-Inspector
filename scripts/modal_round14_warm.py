"""R44: CPU-only pinned checkpoint and public data preparation on account4."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_round14_common import STUDIES, attempt, payload_for, reserve, sha

STUDY = "round14-warm"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, directory):
    from huggingface_hub import hf_hub_download
    from modal_pilot import cache

    baseline.data.reload()
    info = p["assets"]["archive"]
    assert sha(info["path"]) == info["sha256"] and Path(info["path"]).stat().st_size == info["bytes"]
    names = {r["path"] for r in info["files"]}
    root = Path(p["data_root"])
    with tarfile.open(info["path"]) as tar:
        members = tar.getmembers()
        assert len(members) == len(names) and all(m.isfile() and m.name in names for m in members)
        tar.extractall(root, filter="data")
    assert all(sha(root / r["path"]) == r["sha256"] for r in info["files"])
    baseline.data.commit()
    cache.reload()
    cfg = p["contract"]
    path = Path(hf_hub_download(cfg["checkpoint_repository"], "model.safetensors", revision=cfg["checkpoint_revision"],
                               cache_dir="/cache/hf/hub", token=False))
    assert path.stat().st_size == cfg["checkpoint_bytes"] and sha(path) == cfg["checkpoint_sha256"]
    prepared = {"status": "prepared", "checkpoint": str(path.resolve()), "resolved_blob_name": path.resolve().name,
                "bytes": path.stat().st_size, "sha256": cfg["checkpoint_sha256"], "test_images_opened": 0, "gpu_calls": 0}
    cache.commit()
    result = {"passed": True, "prepared": prepared, "verified_public_files": len(names), "public_rgb_decoded": 0,
              "scope": "Hash checks and extraction only; no model selection, image decoding or GPU"}
    baseline.write_json(Path(directory) / "result.json", result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=1200, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "prepare", 1200, hourly, lambda: compute(p, directory))


@app.function(cpu=.125, memory=512, timeout=1800, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    reserve(p, directory, [("controller", 1800, rates["controller"]), ("prepare", 1200, rates["cpu"])])
    status, calls = {"status": "running", "phase": "prepare"}, {}
    try:
        job = worker.spawn(p, directory, rates["cpu"])
        calls["prepare"] = job.object_id
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()
        result = job.get()
        status.update(status="completed", phase="result", passed=result["passed"])
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1400])
    baseline.results.reload()
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    p, rates, audit = payload_for(STUDY, ["modal_round14_assets.py", "modal_round14_warm.py"])
    planned = (1230 * rates["cpu"] + 1830 * rates["controller"]) / 3600
    assert planned <= p["contract"]["budget_usd"] and not (STUDIES / STUDY / "launch.json").exists()
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(STUDIES / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": audit})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
