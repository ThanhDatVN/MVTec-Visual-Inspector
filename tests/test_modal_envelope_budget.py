import json

import pytest
from modal_envelope_budget import projected


def test_full_stage_cap_includes_its_already_metered_burn_once(tmp_path):
    studies = tmp_path / "reports/studies/modal"
    stage = studies / "round41-pca-private"
    stage.mkdir(parents=True)
    (stage / "launch.json").write_text(json.dumps({"payload": {"contract": {"account": 2, "budget_usd": 16.47}},
                                                  "budget_guard": {"gross_before_usd": 8.6, "other_open_reservations_usd": {"public": 1.2}}}))
    pack = studies / "round44-pca-public-pack"
    pack.mkdir()
    (pack / "launch.json").write_text(json.dumps({"payload": {"contract": {"account": 2, "budget_usd": .2}}}))
    row = projected(2, 12., .2, repo=tmp_path)
    assert row["anchor_upper_bound_usd"] == pytest.approx(26.27)
    assert row["projected_upper_bound_usd"] == pytest.approx(29.67)
    (stage / "final-billing-and-apps.json").write_text("{}")
    assert projected(2, 22., .2, repo=tmp_path)["projected_upper_bound_usd"] == pytest.approx(25.4)
