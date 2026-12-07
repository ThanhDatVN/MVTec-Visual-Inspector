"""Conservative remaining envelopes: release a worker slot only on a durable receipt."""
from __future__ import annotations

from pathlib import Path

from modal_round14_common import read


def remaining(study, account):
    folder = Path("reports/studies/modal") / study
    if not (folder / "launch.json").exists() or (folder / "final-billing-and-apps.json").exists():
        return 0.
    launch = read(folder / "launch.json")
    if launch["payload"]["contract"]["account"] != account:
        return 0.
    ledger = Path("artifacts/modal") / study / "ledger.jsonl"
    if not ledger.exists():
        return float(launch["payload"]["contract"]["budget_usd"])
    import json
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert all(r["account"] == account for r in rows)
    terminal = {read(p)["stage"] for p in (folder / "attempts").glob("*.json")
                if read(p)["status"] in ("completed", "failed")}
    return sum(r["reserved_usd"] for r in rows if r["action"] not in terminal)
