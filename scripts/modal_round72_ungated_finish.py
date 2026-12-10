"""Repair one terminal page and finalize the unchanged public-qualified native trial."""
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

STUDY = "round72-ungated-finish"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def repair(p, directory):
    from modal_round69_ungated_recovery import render_page

    parent = Path("/results" + p["recovery_parent"]["directory"]) / "render-checkpoints"
    identities = [f for f in parent.iterdir() if f.is_dir()]
    assert len(identities) == 1
    count = len(list((identities[0] / "images").glob("*.json")))
    assert p["contract"]["minimum_parent_checkpoints"] <= count <= 4090
    shutil.copytree(parent, Path(directory) / "render-checkpoints", dirs_exist_ok=True)
    result = render_page(p["contract"]["repair_page"], p, directory)
    result["copied_parent_checkpoints"] = count
    return result


@app.function(cpu=4, memory=16384, timeout=1200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def repair_worker(p, directory, hourly):
    return attempt(p, directory, "repair", 1200, hourly, lambda: repair(p, directory))


@app.function(cpu=4, memory=16384, timeout=3600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def final_worker(p, directory, identity, hourly):
    from modal_round69_ungated_recovery import finalize

    return attempt(p, directory, "finalize", 3600, hourly, lambda: finalize(p, directory, identity))


@app.function(cpu=4, memory=16384, timeout=3600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def recovery_worker(kind, p, directory, identity, hourly):
    from modal_round69_ungated_recovery import finalize

    return attempt(p, directory, "recovery", 3600, hourly,
                   lambda: repair(p, directory) if kind == "repair" else finalize(p, directory, identity, recovery=True))


def terminal_target(graph, call_id):
    def nodes(node):
        yield node
        for child in node.children:
            yield from nodes(child)

    found = [n for root in graph for n in nodes(root) if n.function_call_id == call_id]

    def terminal(node):
        return node.status.name in ("SUCCESS", "FAILURE", "TIMEOUT", "TERMINATED", "CANCELLED") and all(terminal(c) for c in node.children)

    return len(found) == 1 and terminal(found[0])


@app.function(cpu=.125, memory=512, timeout=18000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    slots = [("controller", 18000, rates["controller"]), ("repair", 1200, rates["cpu"]),
             ("finalize", 3600, rates["cpu"]), ("recovery", 3600, rates["cpu"])]
    control = DurableControl(directory, policy=p["identity"], seconds=18000, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "repair"}

    def persist():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    def get(call_id, remaining):
        call = modal.FunctionCall.from_id(call_id)
        try:
            return call.get(timeout=remaining)
        except Exception as exc:
            for _ in range(15):
                if terminal_target(call.get_call_graph(), call_id):
                    return {"passed": False, "terminal_call_id": call_id, "error": type(exc).__name__ + ":" + str(exc)[:1000]}
                time.sleep(2)
            raise RuntimeError("Target still pending/unknown; no duplicate authorized") from exc

    def run(name, spawn, seconds):
        return control.run([name], key=str, spawn=lambda _: spawn(), get=get, worker_seconds=seconds,
                           width=1, after_batch=persist)[name]

    try:
        row = run("repair", lambda: repair_worker.spawn(p, directory, rates["cpu"]).object_id, 1200)
        failures = []
        if not row["passed"]:
            failures.append(row)
            row = run("recovery", lambda: recovery_worker.spawn("repair", p, directory, None, rates["cpu"]).object_id, 3600)
            assert row["passed"], str(row)
        identity = row["identity"]
        status["phase"] = "official_finalize"
        persist()
        result = run("finalize", lambda: final_worker.spawn(p, directory, identity, rates["cpu"]).object_id, 3600)
        if not result["passed"]:
            assert not failures, "The single recovery slot is already consumed"
            failures.append(result)
            result = run("recovery", lambda: recovery_worker.spawn("finalize", p, directory, identity, rates["cpu"]).object_id, 3600)
            assert result["passed"], str(result)
        result.update(repaired_page=row, conditional_recovery_used=bool(failures), original_terminal_failures=failures,
                      recovery_parent=p["recovery_parent"])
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
    name = "configs/experiments/modal/round72-ungated-finish-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    stage, old = closed("round69-ungated-recovery")
    assert stage["receipt"]["root_call"]["status"] == "failed"
    parent = read(ROOT / "round69-ungated-recovery/launch.json")
    calls = read(ROOT / "round69-ungated-recovery/calls.json")
    assert len(calls) == 8 and "finalize" not in calls and "recovery" not in calls
    assert all(a["status"] == "completed" for a in stage["budget"]["attempts"]) and len(stage["budget"]["attempts"]) == 7
    missing = [r for r in stage["budget"]["reservations_without_attempt_receipt"] if r["action"] == "render-3072-3584"]
    assert len(missing) == 1 and missing[0]["reserved_usd"] == cfg["retained_r69_missing_started_usd"]
    assert cfg["recipe"] == old["contract"]["recipe"] and cfg["submission_name"] == old["contract"]["submission_name"]
    p = {**old, "contract": cfg, "recovery_parent": {"study": "round69-ungated-recovery", "directory": parent["remote_directory"],
         "launch_sha256": sha(ROOT / "round69-ungated-recovery/launch.json"),
         "final_sha256": sha(ROOT / "round69-ungated-recovery/final-billing-and-apps.json")},
         "sources": {**old["sources"], "modal_round72_ungated_finish.py": sha(Path(__file__))},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    p.pop("identity")
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    keys = ("budget_usd", "egress_hold_usd", "retained_failed_export_envelope_usd", "retained_closed_driver_hold_usd",
            "retained_r69_missing_started_usd", "future_research_hold_usd", "overhead_reserve_usd")
    upper = gross + sum(cfg[k] for k in keys)
    assert upper <= 30
    rates = {"cpu": 4*float(live["cpu_hour_cost"]) + 16*float(live["mem_gib_hour_cost"]),
             "controller": .125*float(live["cpu_hour_cost"]) + .5*float(live["mem_gib_hour_cost"])}
    planned = ((1230+2*3630)*rates["cpu"] + 18030*rates["controller"])/3600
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
