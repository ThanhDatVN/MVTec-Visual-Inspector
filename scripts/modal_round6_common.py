"""R29 uses closed R25/R28 references and a bounded account1 envelope."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint


def make_payload(names):
    if os.environ.get("MVI_MODAL_ACCOUNT") != "1":
        raise ValueError("use modal_env account1")
    root = baseline.REPO / "reports/studies/modal"
    cfg = json.loads(
        (baseline.REPO / "configs/experiments/modal/round6-response-v1.json").read_text()
    )
    if cfg["budget_usd"] != 3.4 or cfg["categories"] != ["sheet_metal", "wallplugs"]:
        raise ValueError("unregistered cap/categories")
    for study in ("round3-eight", "round4-cls", "round5-local", "round5-outputsplit"):
        final = json.loads((root / study / "final-billing-and-apps.json").read_text())
        if (
            final["root_call"]["status"] != "completed"
            or not all(final["source_checks"].values())
            or any(int(a["tasks"]) for a in final["apps"])
        ):
            raise ValueError("closed audited references required")
    source = json.loads((root / "round5-local/launch.json").read_text())
    payload = {
        k: v for k, v in source["payload"].items() if k not in ("contract", "identity", "sources")
    }
    masks = json.loads((root / "round5-outputsplit/launch.json").read_text())
    payload.update(
        contract=cfg,
        mask_directory=masks["remote_directory"],
        mask_result_sha256=hashlib.sha256(
            (root / "round5-outputsplit/result.json").read_bytes()
        ).hexdigest(),
        sources={
            n: hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest()
            for n in names
        },
    )
    payload["identity"] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if gross + cfg["budget_usd"] + 1 > 25:
        raise ValueError("gross plus study cap and unmetered reserve exceeds25")
    live = workspace.billing.rates()
    cpu, mem = float(live["cpu_hour_cost"]), float(live["mem_gib_hour_cost"])
    rates = {
        "cpu": 4 * cpu + 16 * mem,
        "gpu": float(live["gpu_hour_cost_h100"]) + 4 * cpu + 64 * mem,
        "controller": 0.125 * cpu + 0.5 * mem,
    }
    audit = {
        "gross_before_usd": gross,
        "new_cap_usd": 3.4,
        "unmetered_reserve_usd": 1,
        "main_cap_usd": 25,
        "old_studies_closed": True,
        "historical_rice_gate": "FAIL unchanged",
    }
    return payload, rates, audit


def mask_reference(payload):
    from inspector.utils.hashing import hash_file

    path = Path("/results" + payload["mask_directory"]) / "result.json"
    if hash_file(path) != payload["mask_result_sha256"]:
        raise ValueError("R28 mask package result changed")
    return json.loads(path.read_text())
