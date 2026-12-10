"""Account4 envelopes for paired seed replication, preserving every earlier source."""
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

STUDIES = baseline.REPO / "reports/studies/modal"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def closed(study, must_pass=True):
    folder = STUDIES / study
    final = read(folder / "final-billing-and-apps.json")
    assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
    if must_pass:
        assert final["root_call"]["passed"]
    assert read(folder / "closeout.json")["owned_app_info"]["lifecycle"]["state"] == "stopped"
    return read(folder / "launch.json"), read(folder / "result.json")


def payload_for(study, names):
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    old, _ = closed("round13-four-head-screen", must_pass=False)
    cfg = read(baseline.REPO / "configs/experiments/modal" / (study + "-v1.json"))
    p = old["payload"]
    p.update(contract=cfg, design=cfg.get("design", p["design"]), data_root="/data/round14-seed",
             sources={n: sha(baseline.REPO / "scripts" / n) for n in sorted(set(p["sources"]) | set(names) | {"modal_round14_common.py"})})
    transfer = STUDIES / "round14-assets/transfer.json"
    if transfer.exists():
        p["assets"] = read(transfer)
    if study != "round14-warm":
        warm, result = closed("round14-warm")
        assert result["passed"]
        p["prepared"] = result["prepared"]
        p["warm_reference"] = {"directory": warm["remote_directory"], "result_sha256": sha(STUDIES / "round14-warm/result.json")}
    p["identity"] = fingerprint({k: v for k, v in p.items() if k != "identity"})
    w = modal.Workspace.from_context()
    gross = float(w.billing.summary().metered_cost)
    assert cfg["account"] == 4 and gross + cfg["budget_usd"] + 2 <= 25
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert all(int(a["tasks"]) == 0 for a in apps if a["description"].startswith("mvi-"))
    live = w.billing.rates()
    cpu, mem = float(live["cpu_hour_cost"]), float(live["mem_gib_hour_cost"])
    rates = {"cpu": 4 * cpu + 16 * mem, "gpu": float(live["gpu_hour_cost_h100"]) + 4 * cpu + 64 * mem,
             "controller": .125 * cpu + .5 * mem}
    return p, rates, {"account": 4, "gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"],
                       "main_cap_usd": 25, "legacy_and_unmetered_reserve_usd": 2,
                       "scope": "New account4 stage. Account3 ledgers, failed quality gates and rice reproduction gate remain unchanged"}


def source_gate(p):
    assert all(sha(Path("/workspace/scripts") / n) == h for n, h in p["sources"].items())


def reserve(p, directory, slots):
    baseline.results.reload()
    path = Path(directory) / "ledger.jsonl"
    assert not path.exists()
    for name, seconds, hourly in slots:
        reserve_call(path, account=4, action=name, hourly=hourly, seconds=seconds, cap=p["contract"]["budget_usd"])
    baseline.results.commit()


def attempt(p, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    source_gate(p)
    rows = [r for s in (Path(directory) / "ledger.jsonl").read_text().splitlines() if (r := json.loads(s))["action"] == stage]
    marker = Path(directory) / "started" / (stage + ".json")
    assert len(rows) == 1 and rows[0]["account"] == 4 and not marker.exists()
    assert rows[0]["reserved_usd"] >= hourly * (seconds + 30) / 3600 - 1e-12
    action = stage + "-" + uuid.uuid4().hex[:10]
    baseline.write_json(marker, {"stage": stage, "action": action, "started_utc": time.time()})
    baseline.results.commit()
    started = time.perf_counter()
    try:
        result, status, error = function(), "completed", None
    except Exception as exc:
        result, status, error = None, "failed", f"{type(exc).__name__}: {str(exc)[:1000]}"
    baseline.write_json(Path(directory) / "attempts" / (action + ".json"),
                        {"stage": stage, "status": status, "seconds": time.perf_counter() - started, "hourly_usd": hourly, "error": error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return result


def preflight(p, directory):
    from modal_head_common import verified

    baseline.data.reload()
    baseline.results.reload()
    assert sha(Path("/results" + p["warm_reference"]["directory"]) / "result.json") == p["warm_reference"]["result_sha256"]
    assert sha(p["prepared"]["checkpoint"]) == p["prepared"]["sha256"]
    assets = p["assets"]
    folder = Path("/results" + assets["remote_directory"])
    assert sha(folder / "reference.json") == assets["reference_sha256"]
    reference = read(folder / "reference.json")
    for cat in p["contract"]["categories"]:
        roles = p["roles"][cat]
        assert [len(roles[n]) for n in ("fit", "selection", "audit")] == [48, 8, 8]
        assert [i for n in ("fit", "selection", "audit") for i in roles[n]] == p["normal_ids"][cat]
        assert not set(p["normal_ids"][cat]) & set(p["normal_order"][cat])
        required = set(p["normal_ids"][cat] + p["normal_order"][cat] + p["public_order"][cat])
        for row in p["manifests"][cat]["entries"]:
            if row["id"] in required:
                for name, key in (("id", "sha256"), ("mask", "mask_sha256")):
                    if row[name]:
                        assert sha(Path(p["data_root"]) / cat / "data" / row[name]) == row[key]
        for row in reference["categories"][cat]["files"]:
            path = folder / row["path"]
            assert sha(path) == row["sha256"] and verified(path, row["key"])
    baseline.write_json(Path(directory) / "preflight.json", {"passed": True, "public_rgb_decoded": 0, "checkpoint_sha256": p["prepared"]["sha256"]})
    baseline.results.commit()
    return {"passed": True}
