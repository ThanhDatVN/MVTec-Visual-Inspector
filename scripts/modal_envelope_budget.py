"""Count each registered full-stage envelope once, including its already metered burn."""
from __future__ import annotations

import json
from pathlib import Path


def projected(account, gross, new_cap=0., *, repo=None):
    root = Path(repo) if repo else Path(__file__).resolve().parents[1]
    studies = root / "reports/studies/modal"
    anchor_name = {2: "round41-pca-private", 3: "round51-proxy-private", 4: "round51-proxy-private", 5: "round41-mining-private"}[account]
    folder = studies / anchor_name
    active_anchor = (folder / "launch.json").exists() and not (folder / "final-billing-and-apps.json").exists()
    if active_anchor:
        active_anchor = json.loads((folder / "launch.json").read_text())["payload"]["contract"]["account"] == account
    extra = []
    for name in ("round44-base-public-pack", "round44-pca-public-pack", "round44-hm-public-pack", "round44-base-private-pack",
                 "round44-pca-private-pack", "round44-hm-private-pack", "round52-native-export"):
        path = studies / name
        if not (path / "launch.json").exists():
            continue
        doc = json.loads((path / "launch.json").read_text())
        if doc["payload"]["contract"]["account"] == account and (active_anchor or not (path / "final-billing-and-apps.json").exists()):
            extra.append({"study": name, "cap_usd": doc["payload"]["contract"]["budget_usd"]})
    if active_anchor:
        launch = json.loads((folder / "launch.json").read_text())
        guard = launch["budget_guard"]
        assert launch["payload"]["contract"]["account"] == account
        bound = guard["gross_before_usd"] + launch["payload"]["contract"]["budget_usd"]
        bound += sum(guard.get("other_open_reservations_usd", {}).values())
        # A cap contains all burn of that stage, both past and future. Adding
        # its entire cap again to the live meter would double-count its burn.
        compute = max(gross, bound) + sum(r["cap_usd"] for r in extra) + new_cap
    else:
        bound = None
        compute = gross + sum(r["cap_usd"] for r in extra) + new_cap
    egress = 1.0 if account == 2 else .6
    return {"gross_usd": gross, "anchor_study": anchor_name if active_anchor else None, "anchor_upper_bound_usd": bound,
            "additional_registered_compute_caps": extra, "new_compute_cap_usd": new_cap,
            "compute_upper_bound_usd": compute, "egress_hold_usd": egress, "reserve_usd": 2,
            "projected_upper_bound_usd": compute + egress + 2}
