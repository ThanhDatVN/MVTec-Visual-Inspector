"""Record owned-stage shutdown without falsely declaring independent private workers stopped."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal
from modal_open_budget import remaining

from inspector.utils.hashing import hash_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    assert Path(args.study).name == args.study
    folder = Path("reports/studies/modal") / args.study
    launch = json.loads((folder / "launch.json").read_text())
    final = json.loads((folder / "final-billing-and-apps.json").read_text())
    account = launch["payload"]["contract"]["account"]
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account) and all(final["source_checks"].values())
    app_id = final["shutdown"]["app_id"]
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", app_id, "--json"], text=True))
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    others = [a for a in apps if a["description"].startswith("mvi-") and int(a["tasks"])]
    assert info["lifecycle"]["state"] == "stopped" and info["app_id"] == app_id
    assert all(a["app_id"] != app_id and a["description"] == "mvi-round41-private-components" for a in others)
    gross = float(modal.Workspace.from_context().billing.summary().metered_cost)
    held = sum(remaining(s, account) for s in ("round41-mining-private", "round41-pca-private"))
    assert gross + held + .6 + 2 <= 30
    receipt = {"account": account, "captured_at_utc": datetime.now(timezone.utc).isoformat(), "owned_app_info": info,
               "owned_active_tasks": 0, "other_active_mvi_apps": others, "gross_usd": gross, "other_open_envelopes_usd": held,
               "launch_sha256": hash_file(folder / "launch.json"), "final_receipt_sha256": hash_file(folder / "final-billing-and-apps.json"),
               "scope": "Owned stage terminal and stopped; independent explicitly reserved private component calls may continue"}
    (folder / "owned-closeout.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"study": args.study, "owned_active_tasks": 0, "other_active_apps": len(others), "gross_usd": gross, "other_open_usd": held}))


if __name__ == "__main__":
    main()
