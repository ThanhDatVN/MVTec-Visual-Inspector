"""Closeout an owned study under its prospectively registered account cap."""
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
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    assert Path(args.study).name == args.study
    folder = Path("reports/studies/modal") / args.study
    launch, final = [json.loads((folder / n).read_text()) for n in ("launch.json", "final-billing-and-apps.json")]
    account = launch["payload"]["contract"]["account"]
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account) and all(final["source_checks"].values())
    app_id = final["shutdown"]["app_id"]
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", app_id, "--json"], text=True))
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    visible = [a for a in apps if a["description"].startswith("mvi-")]
    assert info["app_id"] == app_id and info["lifecycle"]["state"] == "stopped" and not any(int(a["tasks"]) for a in visible)
    billing = dataclasses.asdict(modal.Workspace.from_context().billing.summary())
    cap = launch["budget_guard"]["main_cap_usd"]
    assert cap in (25, 30) and float(billing["metered_cost"]) + 2 <= cap
    row = {"account": account, "captured_at_utc": datetime.now(timezone.utc).isoformat(), "owned_app_info": info,
           "visible_mvi_apps": visible, "visible_active_mvi_tasks": 0, "billing": billing,
           "main_cap_usd": cap, "legacy_and_overhead_reserve_usd": 2, "scope": "Cumulative meter, not study invoice"}
    (folder / "closeout.json").write_text(json.dumps(row, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"study": args.study, "state": "stopped", "active_tasks": 0, "gross_usd": str(billing["metered_cost"])}))


if __name__ == "__main__":
    main()
