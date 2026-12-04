"""Direct owned-ID shutdown and live account3 meter for the scoring studies."""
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
    parser.add_argument("--study", default="round11-residual-scoring",
                        choices=("round11-residual-scoring", "round11-fusion", "round12-robust-location", "round12-robust-location-stable"))
    args = parser.parse_args()
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    folder = Path("reports/studies/modal") / args.study
    final = json.loads((folder / "final-billing-and-apps.json").read_text())
    assert final["root_call"]["status"] in ("completed", "failed") and all(final["source_checks"].values())
    app_id = final["shutdown"]["app_id"]
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", app_id, "--json"], text=True))
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    visible = [a for a in apps if a["description"].startswith("mvi-")]
    assert info["app_id"] == app_id and info["lifecycle"]["state"] == "stopped"
    assert all(int(a["tasks"]) == 0 for a in visible)
    billing = dataclasses.asdict(modal.Workspace.from_context().billing.summary())
    assert float(billing["metered_cost"]) + 2 <= 25
    out = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "account": 3, "study": args.study,
           "owned_app_info": info, "visible_mvi_apps": visible, "visible_active_mvi_tasks": 0,
           "billing": billing, "main_cap_usd": 25, "legacy_and_overhead_reserve_usd": 2,
           "scope": "Cumulative meter can lag/revise; not study-only cost. Direct owned-ID lifecycle is separate from recent-app listing."}
    (folder / "closeout.json").write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"study": args.study, "owned_app_state": "stopped", "active_mvi_tasks": 0, "gross_usd": str(billing["metered_cost"])}))


if __name__ == "__main__":
    main()
