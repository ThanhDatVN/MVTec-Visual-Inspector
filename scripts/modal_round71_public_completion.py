"""Finish unchanged wall scorer inference on account4; reuse completed metal outputs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

STUDY = "round71-public-completion"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def restore(p, grant, directory):
    import asyncio
    import hashlib

    from modal_bundle_io import safe_relative
    from modal_local_blocks import download

    archive = p["source_bundle"]["archive"]
    public = {"filename": "source.tar.gz", "bytes": archive["bytes"], "sha256": archive["sha256"]}
    assert all(grant[k] == public[k] for k in public)
    path = asyncio.run(download(public, grant, Path(directory) / "downloads"))
    with tarfile.open(path, "r:gz") as tar:
        members = tar.getmembers()
        assert len({m.name for m in members}) == len(members) and all(m.isfile() for m in members)
        index_member = tar.getmember("bundle-index.json")
        assert index_member.size <= 2 << 20
        raw = tar.extractfile(index_member).read()
        assert hashlib.sha256(raw).hexdigest() == archive["index_sha256"]
        index = json.loads(raw)
        assert index["passed"] and index["source_payload_identity"] == p["source_bundle"]["source_payload_identity"]
        assert index["raw_images_included"] == index["gt_included"] == 0
        expected = {r["path"]: r for r in index["files"]}
        assert len(expected) == len(index["files"]) and {m.name for m in members} == {"bundle-index.json", *expected}
        root = Path(directory).resolve()
        for member in members:
            if member.name == "bundle-index.json":
                continue
            relative = safe_relative(member.name)
            assert relative.parts[0] in p["contract"]["categories"] and member.size == expected[member.name]["bytes"]
            destination = root / member.name
            assert destination.resolve().is_relative_to(root) and not destination.is_symlink()
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output, 4 << 20)
            assert sha(destination) == expected[member.name]["sha256"]
    for cat in p["contract"]["categories"]:
        assert read(Path(directory) / cat / "normal.json")["passed"]
    wall = read(Path(directory) / "wallplugs/normal.json")
    assert sha(Path(directory) / "wallplugs/fitted.npz") == wall["fit"]["sha256"]
    entries = {r["id"]: r for r in p["legacy"]["manifests"]["wallplugs"]["entries"]}
    for ident in [r["id"] for r in wall["records"][:2]] + p["legacy"]["public_order"]["wallplugs"]:
        assert sha(Path(p["legacy"]["data_root"]) / "wallplugs/data" / ident) == entries[ident]["sha256"]
    weight = Path(p["prepared"]["checkpoint"])
    assert weight.stat().st_size == p["prepared"]["bytes"] and weight.resolve().name == p["prepared"]["resolved_blob_name"]
    baseline.results.commit()
    return {"passed": True, "files_sha_verified": len(expected), "required_rgb_sha_verified": 152, "new_fit_originals": 0, "raw_images_transferred": 0}


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def restore_worker(p, grant, directory, hourly):
    return attempt(p, directory, "restore", 600, hourly, lambda: restore(p, grant, directory))


@app.function(gpu="H100", cpu=4, memory=65536, timeout=720, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def public_worker(p, directory, hourly):
    from modal_round68_matched_recovery import compute

    return attempt(p, directory, "wallplugs-public", 720, hourly, lambda: compute("wallplugs", "test_public", p, directory))


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pack_worker(p, directory, hourly):
    from modal_round68_matched_recovery import package

    return attempt(p, directory, "pack", 300, hourly, lambda: package(p, directory))


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, grant, directory, rates):
    slots = [("controller", 10800, rates["controller"]), ("restore", 600, rates["cpu"]),
             ("wallplugs-public", 720, rates["gpu"]), ("pack", 300, rates["cpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=10800, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "restore"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    def get(call, remaining):
        result = modal.FunctionCall.from_id(call).get(timeout=remaining)
        assert result["passed"]
        return result

    try:
        control.run(["restore"], key=str, spawn=lambda _: restore_worker.spawn(p, grant, directory, rates["cpu"]).object_id,
                    get=get, worker_seconds=600, width=1, after_batch=persist)
        status["phase"] = "wall_public"
        persist()
        control.run(["wallplugs-public"], key=str, spawn=lambda _: public_worker.spawn(p, directory, rates["gpu"]).object_id,
                    get=get, worker_seconds=720, width=1, after_batch=persist)
        status["phase"] = "pack"
        persist()
        result = control.run(["pack"], key=str, spawn=lambda _: pack_worker.spawn(p, directory, rates["cpu"]).object_id,
                             get=get, worker_seconds=300, width=1, after_batch=persist)["pack"]
        result.update(source_bundle=p["source_bundle"], source_account=3, inference_account=4, new_fit_originals=0)
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    name = "configs/experiments/modal/round71-public-completion-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    source, _ = closed("round70-scorer-bridge")
    assert source["result"]["passed"]
    original = read(ROOT / "round68-matched-recovery/launch.json")["payload"]
    family = read(baseline.REPO / "configs/experiments/modal/round66-matched-native-v1.json")
    for key in ("categories", "arms", "eligible_arms", "tie_preference", "normal_ranks", "centroids", "normal_gate", "primary_decision", "component_decision", "matched_decision", "additional_component_contrasts", "selection"):
        assert cfg[key] == family[key]
    legacy = original["legacy"]
    legacy["data_root"] = cfg["inference_data_root"]
    prepared = read(ROOT / "round14-warm/result.json")["prepared"]
    grant_path = baseline.REPO / "artifacts/modal/full-transfer/round70-grants.json"
    grant = read(grant_path)
    assert grant["sha256"] == source["result"]["archive"]["sha256"]
    names = sorted(set(original["sources"]) | {"modal_round71_public_completion.py", "modal_local_blocks.py", "modal_bundle_io.py", "research_native_ablation_transferred.py"})
    p = {"contract": cfg, "legacy": legacy, "prepared": prepared, "source_bundle": source["result"],
         "normal_parent": original["normal_parent"], "copied": original["copied"], "baseline_replay": original["baseline_replay"],
         "family_contract_sha256": original["family_contract_sha256"], "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross + sum(cfg[k] for k in ("budget_usd", "egress_hold_usd", "future_other_hold_usd", "overhead_reserve_usd"))
    assert upper <= 30
    rates = {"cpu": 4*float(live["cpu_hour_cost"]) + 16*float(live["mem_gib_hour_cost"]),
             "gpu": float(live["gpu_hour_cost_h100"]) + 4*float(live["cpu_hour_cost"]) + 64*float(live["mem_gib_hour_cost"]),
             "controller": .125*float(live["cpu_hour_cost"]) + .5*float(live["mem_gib_hour_cost"])}
    planned = (630*rates["cpu"] + 750*rates["gpu"] + 330*rates["cpu"] + 10830*rates["controller"])/3600
    assert planned <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, grant, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id, "payload": p,
                        "rates": rates, "planned_usd": planned, "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    grant_path.unlink()
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper, "urls_logged": False}))
