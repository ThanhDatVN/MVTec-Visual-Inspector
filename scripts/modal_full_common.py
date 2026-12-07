"""Explicit-account reservations and fail-closed attempts for full-export stages."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import modal_baseline as baseline
from modal_round2_common import reserve_call
from modal_round14_common import source_gate


def reserve(p, directory, slots):
    baseline.results.reload()
    path = Path(directory) / "ledger.jsonl"
    assert not path.exists()
    for name, seconds, hourly in slots:
        reserve_call(path, account=p["contract"]["account"], action=name, hourly=hourly,
                     seconds=seconds, cap=p["contract"]["budget_usd"])
    baseline.results.commit()


def attempt(p, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    source_gate(p)
    rows = [r for line in (Path(directory) / "ledger.jsonl").read_text().splitlines()
            if (r := json.loads(line))["action"] == stage]
    marker = Path(directory) / "started" / (stage + ".json")
    assert len(rows) == 1 and rows[0]["account"] == p["contract"]["account"] and not marker.exists()
    assert rows[0]["reserved_usd"] >= hourly * (seconds + 30) / 3600 - 1e-12
    action = stage + "-" + uuid.uuid4().hex[:10]
    baseline.write_json(marker, {"stage": stage, "action": action, "started_utc": time.time()})
    baseline.results.commit()
    started = time.perf_counter()
    try:
        result, status, error = function(), "completed", None
    except Exception as exc:
        result, status, error = None, "failed", type(exc).__name__ + ":" + str(exc)[:1000]
    baseline.write_json(Path(directory) / "attempts" / (action + ".json"),
                        {"stage": stage, "status": status, "seconds": time.perf_counter() - started,
                         "hourly_usd": hourly, "error": error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return result
