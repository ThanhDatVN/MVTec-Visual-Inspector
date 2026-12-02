"""Account budget isolation and deterministic normal-only subset selection."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_round2_common import (
    axis_windows,
    load_category_result,
    normal_selection,
    reserve_call,
    retry_failed_controller,
    save_category_result,
)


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


def test_fixed_context_stitch_covers_every_token_once():
    for length in range(1, 257):
        coverage = [0] * length
        for start, end, keep_start, keep_end in axis_windows(length):
            assert 0 <= start <= keep_start < keep_end <= end <= length
            assert end - start == min(16, length)
            for index in range(keep_start, keep_end):
                coverage[index] += 1
        assert coverage == [1] * length
    with pytest.raises(ValueError):
        axis_windows(0)


def test_category_checkpoint_rejects_changed_inputs_and_corrupt_outputs(tmp_path):
    artifact = tmp_path / 'mask.bin'
    artifact.write_bytes(b'completed mask')
    assert load_category_result(tmp_path, 'inputs-v1') is None
    save_category_result(tmp_path, 'inputs-v1', {'segf1': .5}, {'images': 1})
    row = load_category_result(tmp_path, 'inputs-v1')
    assert row['rows'] == {'segf1': .5}
    with pytest.raises(ValueError, match='identity'):
        load_category_result(tmp_path, 'inputs-v2')
    artifact.write_bytes(b'truncated')
    with pytest.raises(ValueError, match='checksum'):
        load_category_result(tmp_path, 'inputs-v1')


def test_unfinished_or_empty_category_cannot_be_reused(tmp_path):
    assert load_category_result(tmp_path, 'inputs') is None
    with pytest.raises(ValueError, match='empty'):
        save_category_result(tmp_path, 'inputs', {}, {})


def test_preempted_controller_retains_active_children_even_with_sticky_resume_flag():
    assert not retry_failed_controller(True, {'status': 'running'})
    assert not retry_failed_controller(True, {'status': 'completed'})
    assert not retry_failed_controller(False, {'status': 'failed'})
    assert retry_failed_controller(True, {'status': 'failed'})
