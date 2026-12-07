"""Restore the exact R76 normals into an isolated cache, then call the frozen probe."""
from __future__ import annotations

import hashlib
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

STUDY = "round77-early-exit-recovery"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-"+STUDY, image=baseline.image)


def restore_and_compute(p, directory):
    from modal_round76_early_exit import compute

    archive = Path("/results"+p["context"]["remote_path"])
    assert sha(archive) == p["context"]["sha256"]
    rows = {r["id"]: r for r in p["normals"]}
    root = Path(p["contract"]["data_root"]).resolve()
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert len(members) == len(rows) == 8 and {m.name for m in members} == set(rows)
        for member in members:
            relative = safe_relative(member.name)
            row = rows[member.name]
            assert member.isfile() and member.size == row["bytes"]
            raw = tar.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest() == row["sha256"]
            path = root / row["category"] / "data" / relative
            assert path.resolve().is_relative_to(root)
            if path.exists():
                assert sha(path) == row["sha256"]
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
    baseline.data.commit()
    return compute(p, directory)


@app.function(gpu="H100", cpu=4, memory=65536, timeout=180, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(p, directory, hourly):
    return attempt(p, directory, "normal", 180, hourly, lambda: restore_and_compute(p, directory))


@app.function(cpu=.125, memory=512, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    control = DurableControl(directory, policy=p["identity"], seconds=1800,
                             reserve=lambda: reserve(p, directory, [("controller", 1800, rates["controller"]), ("normal", 180, rates["gpu"])]),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    try:
        result = control.run(["normal"], key=str, spawn=lambda _: worker.spawn(p, directory, rates["gpu"]).object_id,
                             get=lambda call, remaining: modal.FunctionCall.from_id(call).get(timeout=remaining), worker_seconds=180, width=1)["normal"]
        assert result["passed"]
        status = {"status": "completed", "phase": "normal_exactness_runtime", "passed": True}
    except Exception as exc:
        status = {"status": "failed", "error": type(exc).__name__+":"+str(exc)[:1200]}
    baseline.results.reload()
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    name = "configs/experiments/modal/round77-early-exit-recovery-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:"+name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    failed, old = closed("round76-early-exit")
    assert failed["receipt"]["root_call"]["status"] == "failed" and not failed["unresolved_started_reservations"]
    assert len(failed["budget"]["attempts"]) == 1 and "FileNotFoundError" in failed["budget"]["attempts"][0]["error"]
    for key in ("indices", "repeats", "timm_version", "eva_module_sha256", "numerical_gate", "runtime_gate", "worker_seconds", "controller_seconds"):
        assert cfg[key] == old["contract"][key]
    original = read(ROOT / "round60-native-mechanism/launch.json")["payload"]
    assert {r["id"]: r["sha256"] for r in original["normals"]} == {r["id"]: r["sha256"] for r in old["normals"]}
    context = baseline.REPO / "artifacts/modal/round60-native-mechanism/normal-only.tar"
    assert sha(context) == original["context"]["sha256"] and context.stat().st_size <= 64 << 20
    remote = "/round77-context/"+sha(context)[:24]+"/normal-only.tar"
    p = {**old, "contract": cfg, "normals": original["normals"], "context": {"remote_path": remote, "sha256": sha(context)},
         "failed_parent": {"launch_sha256": sha(ROOT / "round76-early-exit/launch.json"),
                           "final_sha256": sha(ROOT / "round76-early-exit/final-billing-and-apps.json"), "retained_envelope_usd": .3},
         "sources": {**old["sources"], "modal_round77_early_exit_recovery.py": sha(Path(__file__)), "modal_bundle_io.py": sha(baseline.REPO / "scripts/modal_bundle_io.py")},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    p.pop("identity")
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross+sum(cfg[k] for k in ("budget_usd", "retained_failed_profile_usd", "prior_public_download_hold_usd", "future_other_hold_usd", "overhead_reserve_usd"))
    assert upper <= 30
    rates = {"gpu": float(live["gpu_hour_cost_h100"])+4*float(live["cpu_hour_cost"])+64*float(live["mem_gib_hour_cost"]),
             "controller": .125*float(live["cpu_hour_cost"])+.5*float(live["mem_gib_hour_cost"])}
    planned = (210*rates["gpu"]+1830*rates["controller"])/3600
    assert planned <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    p["identity"] = fingerprint(p)
    directory = "/results/"+STUDY+"/"+p["identity"][:20]
    with baseline.results.batch_upload() as upload:
        upload.put_file(context, remote)
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper}))
