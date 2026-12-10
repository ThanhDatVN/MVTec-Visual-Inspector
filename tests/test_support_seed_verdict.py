"""A failed seed or capture condition must not be hidden by the other seed."""
import copy
import sys
from pathlib import Path

import pytest

pytest.importorskip("modal")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modal_round63_support_seeds import verdict


def test_each_seed_and_shift_are_required_independently():
    cats = ["a", "b"]
    def triple(value):
        return dict.fromkeys(("all", "regular", "shift"), value)
    rule = {"macro_aupro_delta_min": .003, "worst_category_aupro_delta_min": -.01, "regular_shift_macro_delta_min": 0}
    payload = {"contract": {"primary_decision": rule}, "historical_rules": {"current": rule},
               "parent_result": {"seeds": {str(s): {c: {"aupro_005": {"current": triple(.5)}} for c in cats} for s in (1, 2)}}}
    rows = {c: {"passed": True, "aupro_005": {"hard_f16": triple(.6), "ungated_f16": triple(.61)}} for c in cats}
    assert verdict(rows, payload, 1, cats)["passed"]
    shifted = copy.deepcopy(rows)
    for cat in cats:
        shifted[cat]["aupro_005"]["ungated_f16"]["shift"] = .59
    assert not verdict(shifted, payload, 1, cats)["passed"]
    changed_seed = copy.deepcopy(payload)
    for cat in cats:
        changed_seed["parent_result"]["seeds"]["2"][cat]["aupro_005"]["current"] = triple(.62)
    assert verdict(rows, changed_seed, 1, cats)["passed"]
    assert not verdict(rows, changed_seed, 2, cats)["passed"]
