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
from modal_envelope_budget import projected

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
    envelope = projected(account, gross)
    assert envelope["projected_upper_bound_usd"] <= 30
    receipt = {"account": account, "captured_at_utc": datetime.now(timezone.utc).isoformat(), "owned_app_info": info,
               "owned_active_tasks": 0, "other_active_mvi_apps": others, "gross_usd": gross, "cumulative_envelope": envelope,
               "launch_sha256": hash_file(folder / "launch.json"), "final_receipt_sha256": hash_file(folder / "final-billing-and-apps.json"),
               "scope": "Owned stage terminal and stopped; independent explicitly reserved private component calls may continue"}
    (folder / "owned-closeout.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"study": args.study, "owned_active_tasks": 0, "other_active_apps": len(others), "gross_usd": gross,
                      "projected_upper_bound_usd": envelope["projected_upper_bound_usd"]}))


if __name__ == "__main__":
    main()
