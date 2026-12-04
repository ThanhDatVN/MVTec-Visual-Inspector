"""Pinned R33 weights/roles and fresh account3 budget for scoring-only experiments."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified


def read(path):
    return json.loads(path.read_text())


def make_payload():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    root = baseline.REPO / "reports/studies/modal"
    parent = root / "round8-reconstruction"
    old = read(parent / "launch.json")
    for name in ("round8-reconstruction", "round9-layer-controls", "round9-fixed-mean", "round10-boost-diagnostic"):
        final = read(root / name / "final-billing-and-apps.json")
        assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
        assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    cfg = read(baseline.REPO / "configs/experiments/modal/round11-residual-scoring-v1.json")
    assert cfg["budget_usd"] == 4 and cfg["shrinkage"] == .1
    assert cfg["categories"] == old["payload"]["contract"]["categories"]
    payload = old["payload"]
    frozen = {"directory": old["remote_directory"], "identity": payload["identity"], "config": payload["contract"],
              "result_sha256": hashlib.sha256((parent / "result.json").read_bytes()).hexdigest(),
              "metadata_sha256": {c: {n: hashlib.sha256((parent / c / n).read_bytes()).hexdigest() for n in
                                      ("fit-receipt.json", "normal.json", "inference.json")} for c in cfg["categories"]},
              "metrics": read(parent / "result.json")["categories"]}
    names = sorted(set(payload["sources"]) | {"modal_round11_common.py", "modal_round11_query.py", "modal_round11_scoring.py",
                   "modal_residual_statistics.py", "modal_head_common.py", "modal_round2_common.py", "modal_baseline.py", "modal_round9_score.py", "modal_layer_diagnostics.py"})
    payload.update(contract=cfg, frozen_r33=frozen,
                   comparison={name: {"directory": read(root / name / "launch.json")["remote_directory"],
                                      "result_sha256": hashlib.sha256((root / name / "result.json").read_bytes()).hexdigest(),
                                      "metrics": read(root / name / "result.json")["categories"]}
                               for name in ("round9-layer-controls", "round9-fixed-mean")},
                   sources={n: hashlib.sha256((baseline.REPO / "scripts" / n).read_bytes()).hexdigest() for n in names})
    payload["identity"] = fingerprint({k: v for k, v in payload.items() if k != "identity"})
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    assert gross + cfg["budget_usd"] + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    live = workspace.billing.rates()
    cpu, mem = float(live["cpu_hour_cost"]), float(live["mem_gib_hour_cost"])
    rates = {"cpu": 4 * cpu + 16 * mem, "gpu": float(live["gpu_hour_cost_h100"]) + 4 * cpu + 64 * mem,
             "controller": .125 * cpu + .5 * mem}
    audit = {"gross_before_usd": gross, "new_cap_usd": 4, "legacy_and_unmetered_reserve_usd": 2, "main_cap_usd": 25,
             "legacy_exposure_preserved": old["budget_guard"]["legacy_unmatched_or_unclassified_envelopes"],
             "historical_rice_gate": "FAIL unchanged", "scope": "New scoring cap; no old slot or failed quality gate is reset"}
    return payload, rates, audit


def frozen_folder(cat, payload):
    from inspector.utils.hashing import hash_file

    ref = payload["frozen_r33"]
    base = Path("/results" + ref["directory"])
    assert hash_file(base / "result.json") == ref["result_sha256"]
    folder = base / cat
    for name, digest in ref["metadata_sha256"][cat].items():
        assert hash_file(folder / name) == digest
    fit = read(folder / "fit-receipt.json")
    key = fingerprint({"payload": ref["identity"], "cat": cat, "roles": payload["roles"][cat]})
    assert fit["passed"] and fit["key"] == key and hash_file(folder / "weights.npz") == fit["sha256"]
    assert verified(folder / "weights.npz", key)
    return folder, fit


def preflight_compute(payload, directory):
    from modal_pilot import cache

    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    cache.reload()
    checkpoint = Path(payload["prepared"]["checkpoint"])
    assert checkpoint.stat().st_size == payload["prepared"]["bytes"]
    assert checkpoint.resolve().name == payload["prepared"]["resolved_blob_name"]
    rows = {}
    for cat in payload["contract"]["categories"]:
        _, fit = frozen_folder(cat, payload)
        ids = payload["roles"][cat]
        assert [len(ids[n]) for n in ("fit", "selection", "audit")] == [48, 8, 8]
        assert [i for n in ("fit", "selection", "audit") for i in ids[n]] == payload["normal_ids"][cat]
        assert len(set(payload["normal_ids"][cat])) == 64
        assert not set(payload["normal_ids"][cat]) & set(payload["normal_order"][cat])
        root = Path(payload["data_root"]) / cat / "data"
        required = payload["normal_ids"][cat] + payload["normal_order"][cat] + payload["public_order"][cat]
        assert all((root / n).is_file() for n in required)
        rows[cat] = {"weights_sha256": fit["sha256"], "path_count": len(required), "fit_originals": 48}
    for info in payload["comparison"].values():
        assert hash_file(Path("/results" + info["directory"]) / "result.json") == info["result_sha256"]
    baseline.write_json(Path(directory) / "preflight.json", {"passed": True, "categories": rows, "public_rgb_opened": 0})
    baseline.results.commit()
    return {"passed": True}
