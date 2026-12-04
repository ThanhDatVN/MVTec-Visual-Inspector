"""Capture direct owned-app lifecycle and live account meter after R36 shutdown."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("round10-boost-diagnostic",))
    args = parser.parse_args()
    account = int(os.environ["MVI_MODAL_ACCOUNT"])
    assert account in (1, 3)
    root = Path("reports/studies/modal")
    study = "round10-b-export" if account == 1 else "round10-balanced-fusion"
    if args.study:
        assert account == 3
        study = args.study
    final = json.loads((root / study / "final-billing-and-apps.json").read_text())
    assert final["root_call"]["status"] in ("completed", "failed") and all(final["source_checks"].values())
    app_id = final["shutdown"]["app_id"]
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", app_id, "--json"], text=True))
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    visible = [a for a in apps if a["description"].startswith("mvi-")]
    assert info["app_id"] == app_id and info["lifecycle"]["state"] == "stopped"
    assert all(int(a["tasks"]) == 0 for a in visible)
    billing = dataclasses.asdict(modal.Workspace.from_context().billing.summary())
    assert float(billing["metered_cost"]) + 2 <= 25
    out = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "account": account, "study": study,
           "owned_app_info": info, "visible_mvi_apps": visible, "visible_active_mvi_tasks": 0,
           "billing": billing, "main_cap_usd": 25, "legacy_and_overhead_reserve_usd": 2,
           "scope": "Direct owned-ID lifecycle, separate from recent-app listing; cumulative meter may lag/revise, not round-only cost."}
    target = root / study / "closeout.json" if args.study else root / f"round10-account{account}-closeout.json"
    target.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"account": account, "owned_app_state": "stopped", "active_mvi_tasks": 0, "gross_usd": str(billing["metered_cost"])}))


if __name__ == "__main__":
    main()
