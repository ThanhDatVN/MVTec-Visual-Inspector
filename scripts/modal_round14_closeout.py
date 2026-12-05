"""Owned-ID lifecycle and meter for paired-seed studies on their explicit accounts."""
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
    parser.add_argument("--study", required=True, choices=("round14-warm", "round14-seed-fit", "round14-seed-screen", "round14-fusion"))
    args = parser.parse_args()
    folder = Path("reports/studies/modal") / args.study
    account = json.loads((folder / "launch.json").read_text())["payload"]["contract"]["account"]
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    final = json.loads((folder / "final-billing-and-apps.json").read_text())
    assert final["root_call"]["status"] in ("completed", "failed") and all(final["source_checks"].values())
    app_id = final["shutdown"]["app_id"]
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", app_id, "--json"], text=True))
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    visible = [a for a in apps if a["description"].startswith("mvi-")]
    assert info["app_id"] == app_id and info["lifecycle"]["state"] == "stopped" and all(int(a["tasks"]) == 0 for a in visible)
    billing = dataclasses.asdict(modal.Workspace.from_context().billing.summary())
    assert float(billing["metered_cost"]) + 2 <= 25
    out = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "account": account, "study": args.study,
           "owned_app_info": info, "visible_mvi_apps": visible, "visible_active_mvi_tasks": 0, "billing": billing,
           "main_cap_usd": 25, "legacy_and_overhead_reserve_usd": 2,
           "scope": "Cumulative workspace meter, not study-only invoice; source/ledger receipts remain separate."}
    (folder / "closeout.json").write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"study": args.study, "state": "stopped", "active_mvi_tasks": 0, "gross_usd": str(billing["metered_cost"])}))


if __name__ == "__main__":
    main()
