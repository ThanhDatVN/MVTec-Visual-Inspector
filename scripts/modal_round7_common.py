"""Account3 reservation and pinned native7B/PCA bridge for R30."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import reserve_call


def make_payload(names):
    if os.environ.get("MVI_MODAL_ACCOUNT") != "3":
        raise ValueError("use modal_env account3")
    root = baseline.REPO / "reports/studies/modal"
    cfg = json.loads((baseline.REPO / "configs/experiments/modal/round7-nn-v1.json").read_text())
    if cfg["budget_usd"] != 5 or cfg["categories"] != ["sheet_metal", "wallplugs"]:
        raise ValueError("unregistered cap/categories")
    old = json.loads((root / "dinov3-7b-map-pilot/launch.json").read_text())
    raw = json.loads((root / "round4-cls/launch.json").read_text())
    metrics = json.loads((root / "round4-cls/result.json").read_text())
    bridge = json.loads((root / "round7-reference/transfer.json").read_text())
    assert bridge["source_account"] == 1 and bridge["destination_account"] == 3
    assert old["payload"]["prepared"]["sha256"] == raw["payload"]["prepared"]["sha256"]
    for name in (
        "round4-cls",
        "round6-response",
        "round3-normal-pairs",
        "round3-context",
        "round3-adapter",
        "round3-decoder",
    ):
        final = json.loads((root / name / "final-billing-and-apps.json").read_text())
        if (
            final["root_call"]["status"] != "completed"
            or not all(final["source_checks"].values())
            or any(int(a["tasks"]) for a in final["apps"])
        ):
            raise ValueError("reference/historical calls not closed and audited")
    payload = {
        "contract": cfg,
        "prepared": old["payload"]["prepared"],
        "data_root": "/data/native-cnn",
        "normal_ids": {c: raw["payload"]["normal_ids"][c] for c in cfg["categories"]},
        "manifests": {c: raw["payload"]["manifests"][c] for c in cfg["categories"]},
        "normal_order": {
            c: [
                r["id"]
                for r in json.loads((root / "round4-cls" / c / "normal.json").read_text())[
                    "records"
                ]
            ]
            for c in cfg["categories"]
        },
        "public_order": {
            c: metrics["categories"][c]["paired_counts"]["ids"] for c in cfg["categories"]
        },
        "pca_directory": bridge["remote_directory"],
        "pca_reference": bridge["reference"],
        "sources": {
            n: hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest()
            for n in names
        },
    }
    assert all(
        payload["normal_ids"][c] == old["payload"]["normal_ids"][c] for c in cfg["categories"]
    )
    payload["identity"] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    unknown = {}
    for name in ("round3-normal-pairs", "round3-context", "round3-adapter", "round3-decoder"):
        b = json.loads((root / name / "budget-ledger.json").read_text())
        if "reservations_without_attempt_receipt" in b:
            unknown[name] = b["reservations_without_attempt_receipt"]
        else:
            unknown[name] = [
                {
                    "account": 3,
                    "action": "legacy-unclassified-envelope",
                    "reserved_usd": b["held_reservations_usd"],
                    "scope": "Old receipt has no unmatched field; conservatively retain its full envelope. This includes completed work and is not a claim that every attempt lacks a receipt.",
                }
            ]
    unknown_total = sum(r["reserved_usd"] for rows in unknown.values() for r in rows)
    if unknown_total > 2 or gross + cfg["budget_usd"] + 2 > 25:
        raise ValueError("gross + new cap + conservative legacy/overhead reserve exceeds25")
    apps = json.loads(
        subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True)
    )
    if any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-")):
        raise ValueError("another MVI job is still active")
    live = workspace.billing.rates()
    cpu, mem = float(live["cpu_hour_cost"]), float(live["mem_gib_hour_cost"])
    rates = {
        "cpu": 4 * cpu + 16 * mem,
        "gpu": float(live["gpu_hour_cost_h100"]) + 4 * cpu + 64 * mem,
        "controller": 0.125 * cpu + 0.5 * mem,
    }
    audit = {
        "gross_before_usd": gross,
        "new_cap_usd": 5,
        "legacy_and_unmetered_reserve_usd": 2,
        "legacy_unmatched_or_unclassified_envelopes": unknown,
        "known_legacy_exposure_usd": unknown_total,
        "main_cap_usd": 25,
        "historical_rice_gate": "FAIL unchanged",
        "scope": "Closed historical timeout caps are not new future work. Old ledgers remain intact; unknown reservations are retained, not assumed zero.",
    }
    return payload, rates, audit


def source_gate(payload):
    from inspector.utils.hashing import hash_file

    for name, digest in payload["sources"].items():
        if hash_file(Path("/workspace/scripts") / name) != digest:
            raise ValueError("registered source changed: " + name)


def reserve_slots(payload, directory, slots):
    baseline.results.reload()
    path = Path(directory) / "ledger.jsonl"
    if path.exists():
        raise ValueError("existing ledger; inspect before recovery")
    for stage, seconds, hourly in slots:
        reserve_call(
            path,
            account=3,
            action=stage,
            hourly=hourly,
            seconds=seconds,
            cap=payload["contract"]["budget_usd"],
        )
    baseline.results.commit()


def attempt(payload, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    source_gate(payload)
    ledger = [json.loads(s) for s in (Path(directory) / "ledger.jsonl").read_text().splitlines()]
    matches = [r for r in ledger if r["action"] == stage and r["account"] == 3]
    marker = Path(directory) / "started" / (stage + ".json")
    if (
        len(matches) != 1
        or matches[0]["reserved_usd"] < hourly * (seconds + 30) / 3600 - 1e-12
        or marker.exists()
    ):
        raise ValueError("slot missing, reused or under-reserved")
    action = stage + "-" + uuid.uuid4().hex[:10]
    baseline.write_json(marker, {"stage": stage, "action": action, "started_utc": time.time()})
    baseline.results.commit()
    started = time.perf_counter()
    try:
        result, status, error = function(), "completed", None
    except Exception as exc:
        result, status, error = None, "failed", f"{type(exc).__name__}: {str(exc)[:1000]}"
    baseline.write_json(
        Path(directory) / "attempts" / (action + ".json"),
        {
            "stage": stage,
            "status": status,
            "seconds": time.perf_counter() - started,
            "hourly_usd": hourly,
            "error": error,
        },
    )
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return result


def pca_fit(cat, payload, backend):
    import numpy as np
    import torch

    from inspector.utils.hashing import hash_file

    info = payload["pca_reference"]["categories"][cat]
    folder = Path("/results" + payload["pca_directory"]) / cat
    if backend != info["backend"]:
        raise ValueError("PCA anchor H100 backend mismatch")
    if hash_file(folder / "raw-fit.npz") != info["files"]["raw-fit.npz"]["sha256"]:
        raise ValueError("transferred raw PCA changed")
    with np.load(folder / "raw-fit.npz", allow_pickle=False) as z:
        fitted = [
            [
                (
                    torch.as_tensor(z[f"raw_mean{i}"].copy(), device="cuda"),
                    torch.as_tensor(z[f"raw_basis{i}"].copy(), device="cuda"),
                )
            ]
            for i in range(2)
        ]
    return fitted, info
