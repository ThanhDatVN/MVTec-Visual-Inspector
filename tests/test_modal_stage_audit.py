import json

import pytest
from modal_stage_audit import owned

from inspector.utils.hashing import hash_file


def test_owned_audit_keeps_independent_active_tasks_visible_and_rejects_live_owner(tmp_path):
    folder = tmp_path / "stage"
    folder.mkdir()
    rows = {"launch.json": {"payload": {"sources": {}}}, "calls.json": {}, "result.json": {"passed": True},
            "budget-ledger.json": {"held_reservations_usd": .1, "cap_usd": .2, "reservations_without_attempt_receipt": []},
            "final-billing-and-apps.json": {"root_call": {"status": "completed"}, "source_checks": {"a": True},
                                           "shutdown": {"app_id": "owned"}, "apps": [{"tasks": "0"}]}}
    for name, value in rows.items():
        (folder / name).write_text(json.dumps(value))
    receipt = {"launch_sha256": hash_file(folder / "launch.json"), "final_receipt_sha256": hash_file(folder / "final-billing-and-apps.json"),
               "owned_app_info": {"app_id": "owned", "lifecycle": {"state": "stopped"}}, "owned_active_tasks": 0,
               "other_active_mvi_apps": [{"description": "mvi-round41-private-components", "tasks": "3"}],
               "gross_usd": 9., "cumulative_envelope": {"projected_upper_bound_usd": 28.}}
    (folder / "owned-closeout.json").write_text(json.dumps(receipt))
    result, _ = owned(folder, tmp_path)
    assert result["result"]["passed"] and result["closeout"]["other_active_mvi_apps"][0]["tasks"] == "3"
    receipt["owned_app_info"]["lifecycle"]["state"] = "running"
    (folder / "owned-closeout.json").write_text(json.dumps(receipt))
    with pytest.raises(AssertionError):
        owned(folder, tmp_path)
