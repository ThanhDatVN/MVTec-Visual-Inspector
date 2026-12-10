"""R27 contract, pinned R20/R25 sources and account1 budget guard."""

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
    cfg = json.loads((baseline.REPO / "configs/experiments/modal/round5-local-v1.json").read_text())
    if cfg["budget_usd"] != 5 or cfg["categories"] != ["sheet_metal", "wallplugs"]:
        raise ValueError("unregistered cap/categories")
    for study in ("round3-eight", "round4-cls", "round4-component-mass"):
        final = json.loads((root / study / "final-billing-and-apps.json").read_text())
        if (
            final["root_call"]["status"] != "completed"
            or not all(final["source_checks"].values())
            or any(int(a["tasks"]) for a in final["apps"])
        ):
            raise ValueError("completed audited references required")
    old = json.loads((root / "round3-eight/launch.json").read_text())
    paired = json.loads((root / "round4-cls/launch.json").read_text())
    payload = {
        "contract": cfg,
        "reference_directory": old["remote_directory"],
        "reference_sha256": hashlib.sha256(
            (root / "round3-eight/result.json").read_bytes()
        ).hexdigest(),
        "reference": json.loads((root / "round3-eight/result.json").read_text()),
        "paired_directory": paired["remote_directory"],
        "paired_result_sha256": hashlib.sha256(
            (root / "round4-cls/result.json").read_bytes()
        ).hexdigest(),
        "paired_files": {
            c: {
                n: hashlib.sha256((root / "round4-cls" / c / n).read_bytes()).hexdigest()
                for n in ("fit-receipt.json", "normal.json", "inference.json", "evaluation.json")
            }
            for c in cfg["categories"]
        },
        "prepared": old["payload"]["prepared"],
        "data_root": "/data/baseline",
        "normal_ids": {c: old["payload"]["normal_ids"][c] for c in cfg["categories"]},
        "manifests": {c: old["payload"]["manifests"][c] for c in cfg["categories"]},
        "sources": {
            n: hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest()
            for n in names
        },
    }
    payload["identity"] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if gross + cfg["budget_usd"] + 1 > 25:
        raise ValueError("gross + study cap + unmetered reserve exceeds account main cap")
    live = workspace.billing.rates()
    cpu, mem = float(live["cpu_hour_cost"]), float(live["mem_gib_hour_cost"])
    rates = {
        "cpu": 4 * cpu + 16 * mem,
        "gpu": float(live["gpu_hour_cost_h100"]) + 4 * cpu + 64 * mem,
        "controller": 0.125 * cpu + 0.5 * mem,
    }
    return (
        payload,
        rates,
        {
            "gross_before_usd": gross,
            "new_cap_usd": cfg["budget_usd"],
            "unmetered_reserve_usd": 1,
            "main_cap_usd": 25,
            "old_studies_completed": True,
            "historical_rice_gate": "FAIL unchanged",
        },
    )


def paired_folder(cat, payload):
    from inspector.utils.hashing import hash_file

    root = Path("/results" + payload["paired_directory"])
    if hash_file(root / "result.json") != payload["paired_result_sha256"]:
        raise ValueError("R25 result changed")
    for name, digest in payload["paired_files"][cat].items():
        if hash_file(root / cat / name) != digest:
            raise ValueError("R25 category receipt changed")
    return root / cat
