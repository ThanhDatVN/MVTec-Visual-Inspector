"""Launch the unchanged PCA private pipeline while bounded classic public queries finish."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_open_budget import remaining
from modal_round14_common import read, sha
from modal_round41_private_components import app, pipeline
from report_round11 import closed

ROOT = baseline.REPO / "reports/studies/modal"


@app.local_entrypoint()
def launch():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "2"
    name = "configs/experiments/modal/round41-pca-private-v2.json"
    cfg = read(baseline.REPO / name)
    shadow, p = closed("round30-pca-shadow")
    seeds, _ = closed("round26-seed-score-recovery")
    data, dp = closed("round40-private-data-account2")
    assert shadow["result"]["passed"] and shadow["result"]["images"] == 1084 and seeds["result"]["passed"] and data["result"]["passed"]
    assert sha(ROOT / "round30-pca-shadow/result.json") == cfg["public_result_sha256"]
    p.update(contract=cfg, records=dp["records"], data_root=dp["data_root"],
             private_permit={"passed": True, "scope": "component cache only after own all-public parity and fixed seed0 recipe",
                             "fusion_export_blocked": True, "public_study": "round30-pca-shadow",
                             "public_result_sha256": cfg["public_result_sha256"], "seed_confirmation": "round26-seed-score-recovery"})
    p["sources"].update({n: sha(baseline.REPO / "scripts" / n) for n in
                         ("modal_round41_private_components.py", "modal_private_component_query.py", "modal_pca_overlap_launch.py")})
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    holds = {"round48-proxy-public": remaining("round48-proxy-public", 2)}
    assert gross + cfg["budget_usd"] + sum(holds.values()) + cfg["future_other_hold_usd"] + cfg["egress_hold_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(a["description"] == "mvi-round47-proxy-classic" for a in apps if a["description"].startswith("mvi-") and int(a["tasks"]))
    rates = {"gpu": float(live["gpu_hour_cost_a100_80gb"]) + 4 * float(live["cpu_hour_cost"]) + 64 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (sum(s + 30 for s in cfg["seconds"].values()) * rates["gpu"] + (cfg["controller_seconds"] + 30) * rates["controller"]) / 3600
    study = "round41-pca-private"
    assert planned <= cfg["budget_usd"] and not (ROOT / study / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    directory = "/results/" + study + "/" + p["identity"][:20]
    job = pipeline.with_options(timeout=cfg["controller_seconds"]).spawn(p, directory, rates)
    baseline.write_json(ROOT / study / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "other_open_reservations_usd": holds,
                                         "future_other_hold_usd": cfg["future_other_hold_usd"], "egress_hold_usd": cfg["egress_hold_usd"],
                                         "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"study": study, "call_id": job.object_id, "planned_usd": planned, "open_public_hold_usd": holds}))
