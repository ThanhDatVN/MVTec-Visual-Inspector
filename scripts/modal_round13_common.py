"""Fresh staged envelopes and fixed roles for the four-head routing/gradient study."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint


def read(path):
    return json.loads(path.read_text())


def make_payload(study, names, cap):
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    root = baseline.REPO / "reports/studies/modal"
    parent = root / "round11-residual-scoring"
    old = read(parent / "launch.json")
    for name in ("round11-residual-scoring", "round12-robust-location-stable"):
        final = read(root / name / "final-billing-and-apps.json")
        assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
        assert read(root / name / "closeout.json")["owned_app_info"]["lifecycle"]["state"] == "stopped"
    cfg = read(baseline.REPO / "configs/experiments/modal" / (study + "-v1.json"))
    assert cfg["budget_usd"] == cap
    payload = old["payload"]
    names = sorted(set(payload["sources"]) | set(names) | {"modal_round13_common.py", "modal_round13_cache.py", "modal_routing_gradient.py"})
    payload.update(contract=cfg, design=cfg["design"], decoder=payload["frozen_r33"]["config"]["decoder"],
                   sources={n: hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest() for n in names})
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    assert gross + cap + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    live = workspace.billing.rates()
    cpu, mem = float(live["cpu_hour_cost"]), float(live["mem_gib_hour_cost"])
    rates = {"cpu": 4 * cpu + 16 * mem, "gpu": float(live["gpu_hour_cost_h100"]) + 4 * cpu + 64 * mem,
             "controller": .125 * cpu + .5 * mem}
    return payload, rates, {"gross_before_usd": gross, "new_cap_usd": cap, "legacy_and_unmetered_reserve_usd": 2,
                           "main_cap_usd": 25, "legacy_exposure_preserved": old["budget_guard"]["legacy_exposure_preserved"]}
