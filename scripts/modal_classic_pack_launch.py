"""Use the frozen exact output-pack worker for the qualified account4 classic output."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import modal
import modal_baseline as baseline
from modal_envelope_budget import projected
from modal_head_common import fingerprint
from modal_round14_common import read, sha
from modal_round44_pack import app, run
from modal_stage_audit import closed

ROOT = baseline.REPO / "reports/studies/modal"


@app.local_entrypoint()
def launch():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    name = "configs/experiments/modal/round55-classic-output-pack-v1.json"
    cfg = read(baseline.REPO / name)
    report, source = closed("round51-proxy-private")
    assert report["result"]["passed"] and report["result"]["images"] == 4090 and source["contract"]["account"] == 4
    p = {"contract": cfg, "source_directory": read(ROOT / "round51-proxy-private/launch.json")["remote_directory"],
         "model_identity": source["model_identity"], "metadata_sha256": {c: sha(ROOT / "round51-proxy-private" / c / "query.json") for c in cfg["categories"]},
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_classic_pack_launch.py", "modal_round44_pack.py", "modal_output_pack.py",
                     "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    envelope = projected(4, gross, cfg["budget_usd"])
    assert envelope["projected_upper_bound_usd"] <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    hourly = 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"])
    study = "round44-base-private-pack"
    assert 1830 * hourly / 3600 <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": 1830 * hourly / 3600,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "cumulative_envelope": envelope,
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": 1830 * hourly / 3600}))
