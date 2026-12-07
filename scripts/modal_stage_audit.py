"""Audit an owned terminal stage while independently budgeted private jobs continue."""
from __future__ import annotations

import json
from pathlib import Path

from inspector.utils.hashing import hash_file

ROOT = Path(__file__).resolve().parents[1]


def closed(study):
    from report_round11 import closed as legacy

    folder = ROOT / "reports/studies/modal" / study
    if (folder / "closeout.json").exists():
        return legacy(study)
    return owned(folder, ROOT)


def owned(folder, repo):
    def read(name):
        return json.loads((folder / name).read_text())

    final, launch, budget, receipt = [read(n) for n in
                                     ("final-billing-and-apps.json", "launch.json", "budget-ledger.json", "owned-closeout.json")]
    assert receipt["launch_sha256"] == hash_file(folder / "launch.json")
    assert receipt["final_receipt_sha256"] == hash_file(folder / "final-billing-and-apps.json")
    assert final["root_call"]["status"] in ("completed", "failed") and all(final["source_checks"].values())
    assert receipt["owned_app_info"]["app_id"] == final["shutdown"]["app_id"]
    assert receipt["owned_app_info"]["lifecycle"]["state"] == "stopped" and receipt["owned_active_tasks"] == 0
    assert all(int(a["tasks"]) == 0 for a in final["apps"])
    assert all(a["description"] == "mvi-round41-private-components" for a in receipt["other_active_mvi_apps"])
    assert receipt["gross_usd"] + receipt["other_open_envelopes_usd"] + .6 + 2 <= 30
    assert all(hash_file(repo / "scripts" / n) == h for n, h in launch["payload"]["sources"].items())
    assert budget["held_reservations_usd"] <= budget["cap_usd"]
    calls = read("calls.json")
    unstarted, unresolved = [], []
    for row in budget["reservations_without_attempt_receipt"]:
        target = unstarted if row["action"] not in calls and not (folder / "started" / (row["action"] + ".json")).exists() else unresolved
        target.append(row)
    result = read("result.json") if (folder / "result.json").exists() else None
    return {"result": result, "receipt": final, "budget": budget, "closeout": receipt,
            "known_unstarted_slots": unstarted, "unresolved_started_reservations": unresolved,
            "closure_scope": "Owned stage stopped; separately reserved private component stage may remain active"}, launch["payload"]
