"""Resume only six missing banks, retaining the first two exact parent artifacts."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_durable_control import DurableControl
from modal_head_common import fingerprint, verified
from modal_round4_common import attempt, reserve_slots, source_gate
from modal_round14_common import read, sha
from modal_round20_mask_banks import rebuild
from report_round11 import closed

STUDY = "round20-mask-bank-resume"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


@app.function(gpu="A10", cpu=4, memory=32768, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-rebuild", 900, hourly, lambda: rebuild(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    baseline.results.reload()
    cfg = p["contract"]
    slots = [("controller", 7200, rates["controller"])] + [(c + "-rebuild", 900, rates["gpu"]) for c in cfg["categories"]]
    control = DurableControl(directory, policy=p["identity"], seconds=7200,
                             reserve=lambda: reserve_slots(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "rebuild_and_raw_replay", "resumed_waits": bool(control.calls)}

    def progress():
        baseline.results.reload()
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.results.commit()

    def get(call, remaining):
        row = modal.FunctionCall.from_id(call).get(timeout=remaining)
        if not row["passed"]:
            raise ValueError("Raw replay mismatch; no refit or further category fitting")
        return row

    try:
        parent = Path("/results" + p["parent"]["directory"])
        rows, locations = {}, {}
        for cat, proof in p["parent"]["completed"].items():
            assert sha(parent / cat / "replay.json") == proof["replay_sha256"]
            assert sha(parent / cat / "bank-metadata.json") == proof["metadata_sha256"]
            meta = read(parent / cat / "bank-metadata.json")
            assert sha(parent / cat / "bank.npz") == meta["sha256"] == proof["bank_sha256"]
            assert verified(parent / cat / "bank.npz", meta["key"])
            rows[cat] = read(parent / cat / "replay.json")
            assert rows[cat]["passed"]
            locations[cat] = p["parent"]["directory"]
        progress()
        completed = control.run(cfg["categories"], key=lambda c: c + "-rebuild",
                                spawn=lambda c: worker.spawn(c, p, directory, rates["gpu"]).object_id,
                                get=get, worker_seconds=900, width=2, after_batch=progress)
        for cat in cfg["categories"]:
            rows[cat], locations[cat] = completed[cat + "-rebuild"], directory.removeprefix("/results")
        assert set(rows) == set(cfg["all_categories"])
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": rows, "artifact_directories": locations,
                            "completed_parent_banks_retrained": False, "parent_failure_and_slots_preserved": True,
                            "private_inference": False, "production_promotion": False})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    progress()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    stage, p = closed("round20-mask-bank-recovery")
    assert stage["receipt"]["root_call"]["status"] == "failed" and not stage["unresolved_started_reservations"]
    cfg = read(baseline.REPO / "configs/experiments/modal/round20-mask-bank-resume-v1.json")
    parent = ROOT / "round20-mask-bank-recovery"
    completed = {}
    for cat in cfg["completed_parent_categories"]:
        proof = read(parent / cat / "replay.json")
        assert proof["passed"]
        completed[cat] = {"replay_sha256": sha(parent / cat / "replay.json"), "metadata_sha256": sha(parent / cat / "bank-metadata.json"),
                          "bank_sha256": proof["bank_sha256"]}
    p.update(contract=cfg, parent={"directory": read(parent / "launch.json")["remote_directory"], "completed": completed})
    for name in ("modal_round20_mask_resume.py", "modal_durable_control.py"):
        p["sources"][name] = sha(baseline.REPO / "scripts" / name)
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + cfg["future_transfer_and_pack_cap_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"gpu": float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (5580 * rates["gpu"] + 7230 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round20-mask-bank-resume-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"],
                                         "future_transfer_and_pack_cap_usd": cfg["future_transfer_and_pack_cap_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
