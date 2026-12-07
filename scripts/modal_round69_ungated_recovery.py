"""Durable bounded CPU pages and one explicit recovery for the qualified ungated trial."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

STUDY = "round69-ungated-recovery"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def prepare(p):
    import numpy as np
    from modal_export_context import restore

    from inspector.utils.hashing import hash_bytes

    context = Path("/results" + p["context"]["remote_path"])
    assert sha(context) == p["context"]["sha256"]
    restore(context, "/workspace", p["context"]["files"])
    wheel = "/workspace/artifacts/runtime/wheels/tifffile-2026.3.3-py3-none-any.whl"
    installed = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", wheel], capture_output=True, text=True, timeout=180)
    assert installed.returncode == 0, installed.stderr[-1000:]
    import tifffile
    from server_selected_recipe import pack
    from server_ungated_recipe import selected
    from server_validate_bundle import finite_float16

    from inspector.models.base import postprocess_map

    assert tifffile.__version__ == "2026.3.3"
    fixtures = read(Path("/workspace/artifacts/private-export/native-render-fixtures/ungated/fixtures.json"))
    assert len(fixtures) == 8
    for item in fixtures:
        path = Path("/workspace") / item["path"]
        assert sha(path) == item["sha256"]
        with np.load(path, allow_pickle=False) as z:
            values = [z[n].copy() for n in ("base", "pca", "hm")]
        size = tuple(item["native"])
        native = finite_float16(postprocess_map(selected(*values, item["tail"]), input_size=size, native_size=size, sigma=0.))
        assert hash_bytes(native.tobytes()) == item["native_float16_bytes_sha256"]
    inputs = {}
    for field, archive in p["input_archives"].items():
        path = Path("/results" + p["existing_input_directory"]) / field
        assert sha(path / "index.json") == archive["index_sha256"]
        _, index, _ = pack(path)
        assert index["images"] == 4090 and index["field"] == field and index["phase"] == "private"
        inputs[field] = path
    return inputs


def render_page(page, p, directory):
    inputs = prepare(p)
    from server_render_ungated_chunks import render
    output = Path("/results" + p["failed_parent_directory"]) / p["contract"]["submission_name"]
    return render(output, pack_paths=inputs, checkpoint_root=Path(directory) / "render-checkpoints",
                  start=page[0], stop=page[1], reuse_checkpoints=Path("/results" + p["failed_parent_directory"]) / "render-checkpoints")


def finalize(p, directory, identity, recovery=False):
    inputs = prepare(p)
    from server_finalize_bundle import finalize as official_finalize
    from server_render_ungated_chunks import render
    from server_validate_bundle import input_manifest

    records = read(Path("/workspace/artifacts/private-export/input-manifest.json"))["records"]
    assert input_manifest("/data/full-private") == records
    checkpoints = Path(directory) / "render-checkpoints"
    assert len(list((checkpoints / identity[:20] / "images").glob("*.json"))) == 4090
    output = Path("/results" + p["failed_parent_directory"]) / p["contract"]["submission_name"]
    doc = render(output, pack_paths=inputs, checkpoint_root=checkpoints)
    assert doc["identity"] == identity and doc["images"] == 4090
    provenance = checkpoints / identity[:20] / "provenance.json"
    shutil.copyfile(provenance, Path(directory) / "render-provenance.json")
    package = Path(directory) / ("package-recovery" if recovery else "package")
    result = official_finalize(output, "/data/full-private", "/workspace/artifacts/research/official-code-utils/MVTecAD2_public_code_utils", package)
    archive, validation = package / result["archive"], package / "validation.json"
    return {"passed": True, "images": 4090, "files": 8180, "native_cpu_public_fixtures_bit_equal": 8,
            "archive": {"path": archive.relative_to(directory).as_posix(), "bytes": archive.stat().st_size, "sha256": result["archive_sha256"]},
            "validation": {"path": validation.relative_to(directory).as_posix(), "bytes": validation.stat().st_size, "sha256": sha(validation)},
            "official_checker_passed": result["official_checker_passed"], "archive_members_readback": result["archive_members_readback"],
            "input_archives": p["input_archives"], "public_quality_sha256": p["context"]["public_quality_sha256"],
            "reused_previous_renderer_images": sum("reused_from_identity" in r for r in doc["records"]),
            "new_gpu_inference": False, "private_gt_opened": 0, "private_quality_evaluated": False, "web_submitted": False,
            "final_method_declared": False}


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def page_worker(page, p, directory, hourly):
    name = f"render-{page[0]:04d}-{page[1]:04d}"
    return attempt(p, directory, name, 900, hourly, lambda: render_page(page, p, directory))


@app.function(cpu=4, memory=16384, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def final_worker(p, directory, identity, hourly):
    return attempt(p, directory, "finalize", 2400, hourly, lambda: finalize(p, directory, identity))


@app.function(cpu=4, memory=16384, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def recovery_worker(kind, page, identity, p, directory, hourly):
    return attempt(p, directory, "recovery", 2400, hourly,
                   lambda: render_page(page, p, directory) if kind == "render" else finalize(p, directory, identity, recovery=True))


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    pages = p["contract"]["render_pages"]
    def name(page):
        return f"render-{page[0]:04d}-{page[1]:04d}"
    slots = [("controller", 18000, rates["controller"]), ("finalize", 2400, rates["cpu"]), ("recovery", 2400, rates["cpu"])]
    slots += [(name(page), 900, rates["cpu"]) for page in pages]
    control = DurableControl(directory, policy=p["identity"], seconds=18000, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "render_pages"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    def get(call_id, remaining):
        call = modal.FunctionCall.from_id(call_id)
        try:
            return call.get(timeout=remaining)
        except Exception as exc:
            def terminal(node):
                return node.status.name in ("SUCCESS", "FAILURE", "TIMEOUT", "TERMINATED", "CANCELLED") and all(terminal(c) for c in node.children)
            # SDK get() can expose an exception before the call graph catches up.
            # Bounded read-only polling does not authorize duplicating a pending call.
            observed = False
            for _ in range(10):
                graph = call.get_call_graph()
                if graph and all(terminal(n) for n in graph):
                    observed = True
                    break
                time.sleep(2)
            assert observed, "Pending/unknown call cannot be duplicated"
            return {"passed": False, "error": type(exc).__name__ + ":" + str(exc)[:800], "terminal_call_id": call_id}

    try:
        rows = control.run(pages, key=name, spawn=lambda page: page_worker.spawn(page, p, directory, rates["cpu"]).object_id,
                           get=get, worker_seconds=900, width=2, after_batch=persist)
        failures = [(page, rows[name(page)]) for page in pages if not rows[name(page)]["passed"]]
        assert len(failures) <= 1, "Only one pre-reserved recovery is allowed"
        recovery_used = bool(failures)
        if failures:
            page, _failure = failures[0]
            recovered = control.run(["recovery"], key=str, spawn=lambda _: recovery_worker.spawn("render", page, None, p, directory, rates["cpu"]).object_id,
                                    get=get, worker_seconds=2400, width=1, after_batch=persist)["recovery"]
            assert recovered["passed"], str(recovered)
            rows[name(page)] = recovered
        identities = {r["identity"] for r in rows.values()}
        assert len(identities) == 1 and sum(r["images"] for r in rows.values()) == 4090
        identity = identities.pop()
        status["phase"] = "official_finalize"
        persist()
        result = control.run(["finalize"], key=str, spawn=lambda _: final_worker.spawn(p, directory, identity, rates["cpu"]).object_id,
                             get=get, worker_seconds=2400, width=1, after_batch=persist)["finalize"]
        if not result["passed"]:
            assert not recovery_used, "Recovery was already consumed by a render page"
            failures.append(("finalize", result))
            result = control.run(["recovery"], key=str, spawn=lambda _: recovery_worker.spawn("finalize", None, identity, p, directory, rates["cpu"]).object_id,
                                 get=get, worker_seconds=2400, width=1, after_batch=persist)["recovery"]
            assert result["passed"], str(result)
            recovery_used = True
        result.update(render_batches=rows, conditional_recovery_used=recovery_used, original_terminal_failures=failures,
                      failed_parent_preserved=p["failed_parent"], failed_driver_preserved=p["failed_driver"])
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1400])
    persist()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    name = "configs/experiments/modal/round69-ungated-recovery-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    failed, old = closed("round64-ungated-export")
    driver, _ = closed("round67-ungated-chunks")
    assert driver["receipt"]["root_call"]["status"] == "failed"
    assert len(driver["budget"]["attempts"]) == 2 and all(a["status"] == "failed" and "No module named 'tifffile'" in a["error"] for a in driver["budget"]["attempts"])
    assert failed["receipt"]["root_call"]["status"] == "failed"
    assert len(failed["unresolved_started_reservations"]) == 1
    parent = read(ROOT / "round64-ungated-export/launch.json")
    names = ("modal_round69_ungated_recovery.py", "server_render_ungated_chunks.py", "server_render_ungated.py", "server_ungated_recipe.py",
             "research_support_gates.py", "server_selected_recipe.py", "server_validate_bundle.py", "server_finalize_bundle.py", "modal_stage_audit.py",
             "modal_export_context.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py",
             "modal_baseline.py", "modal_durable_control.py", "server_verify_ungated_chunks_provenance.py")
    p = {"contract": cfg, "context": old["context"], "input_archives": old["input_archives"], "existing_input_directory": old["existing_input_directory"],
         "failed_parent_directory": parent["remote_directory"],
         "failed_parent": {"study": "round64-ungated-export", "launch_sha256": sha(ROOT / "round64-ungated-export/launch.json"),
                           "final_sha256": sha(ROOT / "round64-ungated-export/final-billing-and-apps.json"), "retained_envelope_usd": .7},
         "failed_driver": {"study": "round67-ungated-chunks", "launch_sha256": sha(ROOT / "round67-ungated-chunks/launch.json"),
                           "final_sha256": sha(ROOT / "round67-ungated-chunks/final-billing-and-apps.json"), "known_failed_hold_usd": .03},
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross + sum(cfg[k] for k in ("budget_usd", "egress_hold_usd", "retained_failed_export_envelope_usd", "retained_closed_driver_hold_usd", "future_research_hold_usd", "overhead_reserve_usd"))
    assert upper <= 30
    rates = {"cpu": 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (8*930*rates["cpu"] + 2*2430*rates["cpu"] + 18030*rates["controller"])/3600
    assert planned <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper}))
