"""Account budget isolation and deterministic normal-only subset selection."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_round2_common import normal_selection, reserve_call


def test_normal_subset_does_not_depend_on_discovery_order():
    ids = [f'train/good/{i}.png' for i in range(20)]
    assert normal_selection(ids, 'vial', 0, 8) == normal_selection(list(reversed(ids)), 'vial', 0, 8)
    with pytest.raises(ValueError):
        normal_selection([*ids, ids[0]], 'vial', 0, 8)


def test_cap_rejects_before_adding_new_call(tmp_path):
    ledger = tmp_path / 'ledger.jsonl'
    reserve_call(ledger, account=2, action='first', hourly=1, seconds=330, cap=.15)
    with pytest.raises(ValueError, match='budget exhausted'):
        reserve_call(ledger, account=2, action='second', hourly=1, seconds=330, cap=.15)
    assert len(ledger.read_text().splitlines()) == 1
    assert json.loads(ledger.read_text())['account'] == 2


def test_accounts_cannot_share_a_reservation_ledger(tmp_path):
    ledger = tmp_path / 'ledger.jsonl'
    reserve_call(ledger, account=1, action='first', hourly=1, seconds=1, cap=1)
    with pytest.raises(ValueError, match='mixed-account'):
        reserve_call(ledger, account=2, action='wrong', hourly=1, seconds=1, cap=1)
