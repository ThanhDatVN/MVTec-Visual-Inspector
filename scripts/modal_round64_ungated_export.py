"""CPU-only new ungated trial archive from already verified private component packs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round64-ungated-export"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, directory):
    import numpy as np
    from modal_export_context import restore
    from server_selected_recipe import pack

    from inspector.utils.hashing import hash_bytes

    context = Path("/results" + p["context"]["remote_path"])
    assert sha(context) == p["context"]["sha256"]
    restore(context, "/workspace", p["context"]["files"])
    wheel = "/workspace/artifacts/runtime/wheels/tifffile-2026.3.3-py3-none-any.whl"
    installed = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", wheel], capture_output=True, text=True, timeout=180)
    assert installed.returncode == 0, installed.stderr[-1000:]
    import tifffile
    from server_finalize_bundle import finalize
    from server_render_ungated import render
    from server_ungated_recipe import selected
    from server_validate_bundle import finite_float16, input_manifest

    from inspector.models.base import postprocess_map

    assert tifffile.__version__ == "2026.3.3"
    fixtures = read(Path("/workspace/artifacts/private-export/native-render-fixtures/ungated/fixtures.json"))
    assert len(fixtures) == 8
    for fixture in fixtures:
        path = Path("/workspace") / fixture["path"]
        assert sha(path) == fixture["sha256"]
        with np.load(path, allow_pickle=False) as z:
            values = [z[f].copy() for f in ("base", "pca", "hm")]
        size = tuple(fixture["native"])
        native = finite_float16(postprocess_map(selected(*values, fixture["tail"]), input_size=size, native_size=size, sigma=0.))
        assert hash_bytes(native.tobytes()) == fixture["native_float16_bytes_sha256"], fixture["category"] + ": CPU F16 fixture differs"
    inputs = {}
    for field, archive in p["input_archives"].items():
        path = Path("/results" + p["existing_input_directory"]) / field
        assert sha(path / "index.json") == archive["index_sha256"]
        _, index, _ = pack(path)
        assert index["images"] == 4090 and index["field"] == field and index["phase"] == "private"
        inputs[field] = path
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
            "new_gpu_inference": False, "private_gt_opened": 0, "private_quality_evaluated": False, "web_submitted": False,
            "final_method_declared": False}


@app.function(cpu=4, memory=16384, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("native-export", 7200, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "ungated_native_render_and_official_check"}
    try:
        result = attempt(p, directory, "native-export", 7200, hourly, lambda: compute(p, directory))
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    from modal_stage_audit import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    name = "configs/experiments/modal/round64-ungated-export-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    seed, _ = closed("round63-support-seeds")
    old, _ = closed("round52-native-export")
    assert seed["result"]["passed"] and old["result"]["passed"]
    context = read(baseline.REPO / "artifacts/private-export/ungated-export-context.json")
    path = baseline.REPO / context["archive"]
    assert sha(path) == context["sha256"]
    old_launch = read(ROOT / "round52-native-export/launch.json")
    remote = "/round64-context/" + context["sha256"][:24] + "/context.tar.gz"
    names = ("modal_round64_ungated_export.py", "modal_export_context.py", "server_render_ungated.py", "server_ungated_recipe.py",
             "server_selected_recipe.py", "research_support_gates.py", "server_validate_bundle.py", "server_finalize_bundle.py",
             "modal_stage_audit.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")
    p = {"contract": cfg, "context": {**{k: v for k, v in context.items() if k != "archive"}, "remote_path": remote},
         "input_archives": old_launch["payload"]["input_archives"], "existing_input_directory": old_launch["remote_directory"] + "/inputs",
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross + cfg["budget_usd"] + cfg["egress_hold_usd"] + cfg["future_research_hold_usd"] + cfg["overhead_reserve_usd"]
    assert upper <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    hourly = 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"])
    planned = 7230 * hourly / 3600
    assert planned <= cfg["budget_usd"]
    with baseline.results.batch_upload() as upload:
        upload.put_file(path, remote)
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper}))
