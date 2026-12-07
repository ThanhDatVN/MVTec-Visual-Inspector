"""Package already validated output records, with no inference or private quality access."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_open_budget import remaining
from modal_output_pack import pack_records
from modal_round14_common import read, sha, source_gate
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-round44-output-pack", image=baseline.image)


@app.function(cpu=4, memory=16384, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("pack", 1800, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "pack"}

    def compute():
        for c, digest in p["metadata_sha256"].items():
            assert sha(Path("/results" + p["source_directory"]) / c / "query.json") == digest
        return pack_records("/results" + p["source_directory"], directory, p["contract"]["categories"],
                            field=p["contract"]["field"], phase=p["contract"]["phase"], model_identity=p["model_identity"])

    try:
        result = attempt(p, directory, "pack", 1800, hourly, compute)
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:800])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main(field: str, phase: str):
    assert field in ("base", "pca", "hm") and phase in ("public", "private")
    name = "configs/experiments/modal/round44-output-pack-v1.json"
    original = read(baseline.REPO / name)
    account = 5 if field == "hm" else (3 if field == "base" and phase == "private" else 2)
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    cfg = {**original, "account": account, "field": field, "phase": phase}
    lane = "mining" if field == "hm" else "pca"
    source_name = ("round48-proxy-public" if phase == "public" else "round51-proxy-private") if field == "base" else ("round30-" + lane + "-shadow" if phase == "public" else "round41-" + lane + "-private")
    report, source = closed(source_name)
    assert report["result"]["passed"]
    p = {"contract": cfg, "source_directory": read(ROOT / source_name / "launch.json")["remote_directory"],
         "model_identity": source["model_identity"], "metadata_sha256": {c: sha(ROOT / source_name / c / "query.json") for c in cfg["categories"]},
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round44_pack.py", "modal_output_pack.py", "modal_full_common.py",
                     "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    holds = {s: remaining(s, account) for s in ("round41-mining-private", "round41-pca-private")}
    assert gross + cfg["budget_usd"] + sum(holds.values()) + cfg["egress_hold_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(a["description"] == "mvi-round41-private-components" for a in apps if a["description"].startswith("mvi-") and int(a["tasks"]))
    hourly = 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"])
    study = f"round44-{field}-{phase}-pack"
    assert 1830 * hourly / 3600 <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert original == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": 1830 * hourly / 3600,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "other_open_reservations_usd": holds,
                                         "egress_hold_usd": cfg["egress_hold_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": 1830 * hourly / 3600}))
