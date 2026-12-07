"""CPU-only exact native rendering and unchanged official archive check on the final owner."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_envelope_budget import projected
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round52-native-export"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, grants, directory):
    import asyncio

    import numpy as np
    from modal_bundle_io import unpack_indexed
    from modal_export_context import restore
    from modal_local_blocks import download

    from inspector.utils.hashing import hash_bytes

    context = Path("/results" + p["context"]["remote_path"])
    assert sha(context) == p["context"]["sha256"]
    restore(context, "/workspace", p["context"]["files"])
    wheel = "/workspace/artifacts/runtime/wheels/tifffile-2026.3.3-py3-none-any.whl"
    installed = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", wheel],
                               capture_output=True, text=True, timeout=180)
    assert installed.returncode == 0, installed.stderr[-1000:]
    import tifffile
    from server_finalize_bundle import finalize
    from server_render_submission import render
    from server_selected_recipe import selected
    from server_validate_bundle import finite_float16, input_manifest

    from inspector.models.base import postprocess_map

    assert tifffile.__version__ == "2026.3.3"
    fixtures = read(Path("/workspace/artifacts/private-export/native-render-fixtures/fixtures.json"))
    assert len(fixtures) == 8
    for fixture in fixtures:
        path = Path("/workspace") / fixture["path"]
        assert sha(path) == fixture["sha256"]
        with np.load(path, allow_pickle=False) as z:
            values = [z[f].copy() for f in ("base", "pca", "hm")]
        size = tuple(fixture["native"])
        native = finite_float16(postprocess_map(selected(*values, fixture["tail"]), input_size=size, native_size=size, sigma=0.))
        assert hash_bytes(native.tobytes()) == fixture["native_float16_bytes_sha256"], fixture["category"] + ": CPU native F16 fixture differs"
    inputs = {}
    for field, item in p["input_archives"].items():
        public = {"filename": field + ".tar", "sha256": item["sha256"], "bytes": item["bytes"]}
        downloads = Path(directory) / "downloads"
        if field == "hm":
            archive = Path("/results" + item["remote_path"])
            assert sha(archive) == item["sha256"]
        else:
            grant = next(g for g in grants["files"] if g["filename"] == field + ".tar")
            assert all(grant[k] == public[k] for k in ("filename", "sha256", "bytes"))
            archive = asyncio.run(download(public, grant, downloads))
        target = Path(directory) / "inputs" / field
        index = unpack_indexed(archive, target, item["index_sha256"])
        assert index["images"] == 4090 and index["field"] == field and index["phase"] == "private"
        inputs[field] = target
    # Original PNG hashes/headers must still agree before constructing outputs.
    registered = read(Path("/workspace/artifacts/private-export/input-manifest.json"))["records"]
    assert input_manifest("/data/full-private") == registered
    submission = Path(directory) / p["contract"]["submission_name"]
    checkpoints = Path(directory) / "render-checkpoints"
    render(submission, pack_paths=inputs, checkpoint_root=checkpoints)
    provenance = list(checkpoints.glob("*/provenance.json"))
    assert len(provenance) == 1
    shutil.copyfile(provenance[0], Path(directory) / "render-provenance.json")
    official = "/workspace/artifacts/research/official-code-utils/MVTecAD2_public_code_utils"
    result = finalize(submission, "/data/full-private", official, Path(directory) / "package")
    archive = Path(directory) / "package" / result["archive"]
    validation = Path(directory) / "package/validation.json"
    return {"passed": True, "images": 4090, "files": 8180, "native_cpu_public_fixtures_bit_equal": 8,
            "archive": {"path": archive.relative_to(directory).as_posix(), "sha256": result["archive_sha256"], "bytes": result["archive_bytes"]},
            "validation": {"path": "package/validation.json", "sha256": sha(validation), "bytes": validation.stat().st_size},
            "official_checker_passed": result["official_checker_passed"], "archive_members_readback": result["archive_members_readback"],
            "input_archives": p["input_archives"], "public_quality_sha256": p["context"]["public_quality_sha256"],
            "private_gt_opened": 0, "private_quality_evaluated": False, "web_submitted": False}


@app.function(cpu=4, memory=16384, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, grants, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("native-export", 7200, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "native_render_and_official_check"}
    try:
        result = attempt(p, directory, "native-export", 7200, hourly, lambda: compute(p, grants, directory))
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    from modal_stage_audit import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    name = "configs/experiments/modal/round52-native-export-v2.json"
    cfg = read(baseline.REPO / name)
    context = read(baseline.REPO / "artifacts/private-export/native-export-context.json")
    path = baseline.REPO / context["archive"]
    assert sha(path) == context["sha256"]
    input_archives = {}
    for field in ("base", "pca", "hm"):
        source_study = {"base": "round51-proxy-private", "pca": "round41-pca-private", "hm": "round41-mining-private"}[field]
        source, _ = closed(source_study)
        assert source["result"]["passed"] and source["result"]["images"] == 4090
        folder = ROOT / f"round44-{field}-private-pack"
        result, launch = read(folder / "result.json"), read(folder / "launch.json")
        assert result["passed"]
        input_archives[field] = {**result["archive"], "remote_path": launch["remote_directory"] + "/" + result["archive"]["path"]}
    grant_path = baseline.REPO / "artifacts/modal/full-transfer/native-export-grants.json"
    grants = read(grant_path)
    assert {g["filename"] for g in grants["files"]} == {"base.tar", "pca.tar"}
    context_remote = "/round52-context/" + context["sha256"][:24] + "/context.tar.gz"
    p = {"contract": cfg, "context": {**{k: v for k, v in context.items() if k != "archive"}, "remote_path": context_remote},
         "input_archives": input_archives,
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round52_native_export.py", "modal_export_context.py", "modal_bundle_io.py",
                     "modal_local_blocks.py", "server_render_submission.py", "server_selected_recipe.py", "server_validate_bundle.py", "server_finalize_bundle.py",
                     "server_public_quality.py", "modal_stage_audit.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py",
                     "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    envelope = projected(5, gross, cfg["budget_usd"])
    envelope.update(egress_hold_usd=cfg["egress_hold_usd"], projected_upper_bound_usd=envelope["compute_upper_bound_usd"] + cfg["egress_hold_usd"] + 2)
    assert envelope["projected_upper_bound_usd"] <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    hourly = 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"])
    assert 7230 * hourly / 3600 <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    with baseline.results.batch_upload() as upload:
        upload.put_file(path, context_remote)
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = run.spawn(p, grants, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": 7230 * hourly / 3600,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "cumulative_envelope": envelope,
                                         "egress_hold_usd": cfg["egress_hold_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    grant_path.unlink()
    print(json.dumps({"call_id": job.object_id, "planned_usd": 7230 * hourly / 3600, "private_gt_opened": 0}))
