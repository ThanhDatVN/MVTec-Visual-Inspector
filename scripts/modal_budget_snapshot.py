"""Read-only cumulative account usage and owned app activity, without credentials."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import modal


def main():
    account = int(os.environ["MVI_MODAL_ACCOUNT"])
    workspace = modal.Workspace.from_context()
    billing = dataclasses.asdict(workspace.billing.summary())
    rates = workspace.billing.rates()
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    owned = [a for a in apps if a["description"].startswith("mvi-")]
    gross = float(billing["metered_cost"])
    captured = datetime.now(timezone.utc)
    local = captured.astimezone(timezone(timedelta(hours=7)))
    row = {"account": account, "captured_at_utc": captured.isoformat(), "captured_at_asia_saigon": local.isoformat(), "billing": billing,
           "rates": rates, "owned_apps": owned, "active_owned_tasks": sum(int(a["tasks"]) for a in owned),
           "user_account_limit_usd": 30, "future_overhead_reserve_usd": 2,
           "new_allocation_room_after_reserve_usd": max(0, 30 - gross - 2),
           "scope": "Cumulative account meter; not per-study invoice or authorization to spend more than30"}
    root = Path("reports/studies/modal/account-budget")
    root.mkdir(parents=True, exist_ok=True)
    (root / f"account{account}-{local:%Y%m%d}.json").write_text(json.dumps(row, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"account": account, "gross_usd": gross, "active_owned_tasks": row["active_owned_tasks"],
                      "allocation_room_usd": row["new_allocation_room_after_reserve_usd"]}))


if __name__ == "__main__":
    main()
