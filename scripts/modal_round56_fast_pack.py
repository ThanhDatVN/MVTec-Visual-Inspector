"""Bounded one-pass private output packaging after the frozen producer closes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_envelope_budget import projected
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_output_pack_fast import pack_records
from modal_round14_common import read, sha, source_gate
from modal_stage_audit import closed

ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-round56-private-output-pack", image=baseline.image)


@app.function(cpu=4, memory=16384, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("pack", 1800, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "one_pass_private_pack"}

    def compute():
        root = Path("/results" + p["source_directory"])
        for cat, digest in p["metadata_sha256"].items():
            assert sha(root / cat / "query.json") == digest
        result = pack_records(root, directory, p["contract"]["categories"], field=p["contract"]["field"],
                              phase="private", model_identity=p["model_identity"])
        assert result["archive"]["images"] == 4090
        return result

    try:
        result = attempt(p, directory, "pack", 1800, hourly, compute)
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main(field: str):
    assert field in ("base", "pca", "hm")
    source_name = {"base": "round51-proxy-private", "pca": "round41-pca-private", "hm": "round41-mining-private"}[field]
    stage, source = closed(source_name)
    assert stage["result"]["passed"] and stage["result"]["images"] == 4090
    account = source["contract"]["account"]
    assert account == {"base": 4, "pca": 2, "hm": 5}[field] and os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    name = "configs/experiments/modal/round56-fast-private-pack-v1.json"
    original = read(baseline.REPO / name)
    cfg = {**original, "field": field, "account": account}
    p = {"contract": cfg, "source_directory": read(ROOT / source_name / "launch.json")["remote_directory"], "model_identity": source["model_identity"],
         "metadata_sha256": {c: sha(ROOT / source_name / c / "query.json") for c in cfg["categories"]},
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round56_fast_pack.py", "modal_output_pack_fast.py", "modal_full_common.py",
                     "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py")}}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    envelope = projected(account, gross, cfg["budget_usd"])
    assert envelope["projected_upper_bound_usd"] <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    hourly = 4 * float(live["cpu_hour_cost"]) + 16 * float(live["mem_gib_hour_cost"])
    study = f"round44-{field}-private-pack"
    assert 1830 * hourly / 3600 <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert original == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": 1830 * hourly / 3600,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "cumulative_envelope": envelope,
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": 1830 * hourly / 3600}))
