"""Prepare an indexed owner-to-owner bridge without recomputing a finished model."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_bundle_io import safe_relative
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

STUDY = "round70-scorer-bridge"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, directory):
    source = Path("/results" + p["source_directory"])
    selected = {}

    def include(relative, digest):
        safe_relative(relative)
        path = source / relative
        assert path.resolve().is_relative_to(source.resolve()) and not path.is_symlink() and sha(path) == digest
        if relative in selected:
            assert selected[relative]["sha256"] == digest
        selected[relative] = {"path": relative, "bytes": path.stat().st_size, "sha256": digest}

    for relative, digest in p["metadata_sha256"].items():
        include(relative, digest)
    metal = read(source / "sheet_metal/inference.json")
    assert metal["passed"] and len(metal["records"]) == 114
    assert [r["id"] for r in metal["records"]] == p["metal_order"]
    for row in metal["records"]:
        assert safe_relative(row["path"]).parts[:2] == ("sheet_metal", "test_public")
        include(row["path"], row["sha256"])
    normal = read(source / "wallplugs/normal.json")
    assert normal["passed"] and len(normal["records"]) == 33
    include("wallplugs/fitted.npz", normal["fit"]["sha256"])
    for row in normal["records"][:2]:
        assert safe_relative(row["path"]).parts[:2] == ("wallplugs", "validation") and not row["label"]
        include(row["path"], row["sha256"])
    index = {"passed": True, "source_payload_identity": p["source_payload_identity"], "files": list(selected.values()),
             "metal_public_images": 114, "wall_normal_images": 33, "raw_images_included": 0, "gt_included": 0}
    path = Path(directory) / "bundle-index.json"
    baseline.write_json(path, index)
    archive = Path(directory) / "source.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        tar.add(path, arcname=path.name, recursive=False)
        for row in selected.values():
            tar.add(source / row["path"], arcname=row["path"], recursive=False)
    assert archive.stat().st_size <= p["contract"]["archive_max_bytes"]
    return {"passed": True, "archive": {"path": archive.name, "bytes": archive.stat().st_size, "sha256": sha(archive), "index_sha256": sha(path)},
            "files": len(selected), "source_payload_identity": p["source_payload_identity"], "raw_images_included": 0, "gt_included": 0}


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("bundle", 600, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "indexed_completed_model_bridge"}
    try:
        result = attempt(p, directory, "bundle", 600, hourly, lambda: compute(p, directory))
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    name = "configs/experiments/modal/round70-scorer-bridge-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    parent, old = closed("round68-matched-recovery")
    assert parent["receipt"]["root_call"]["status"] == "failed" and parent["receipt"]["root_call"]["phase"] == "public"
    folder = ROOT / "round68-matched-recovery"
    metadata = {"sheet_metal/normal.json": sha(folder / "sheet_metal/normal.json"),
                "sheet_metal/inference.json": sha(folder / "sheet_metal/query.json"),
                "wallplugs/normal.json": sha(folder / "wallplugs/normal.json"), "wallplugs/fit.json": sha(folder / "wallplugs/fit.json")}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross + sum(cfg[k] for k in ("budget_usd", "egress_hold_usd", "retained_failed_envelope_usd", "overhead_reserve_usd"))
    assert upper <= 30 and 3*cfg["archive_max_bytes"]/2**30*float(live["egress_gib_cost"]) <= cfg["egress_hold_usd"]
    hourly = 4*float(live["cpu_hour_cost"]) + 16*float(live["mem_gib_hour_cost"])
    planned = hourly*630/3600
    assert planned <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    names = ("modal_round70_scorer_bridge.py", "modal_bundle_io.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")
    p = {"contract": cfg, "source_directory": read(folder / "launch.json")["remote_directory"], "source_payload_identity": old["identity"],
         "metadata_sha256": metadata, "metal_order": old["legacy"]["public_order"]["sheet_metal"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id, "payload": p,
                        "planned_usd": planned, "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper}))
