import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    'modal_budget_reconcile', Path(__file__).resolve().parents[1] / 'scripts/modal_budget_reconcile.py')
assert SPEC is not None and SPEC.loader is not None
budget = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(budget)


def setup_ledger(tmp_path):
    ledger = tmp_path / 'ledger.jsonl'
    entry = {'account': 1, 'category': 'rice', 'action': 'score', 'reserved_usd': .63,
             'hourly_usd': 3.6, 'started_utc': 1.}
    ledger.write_text(json.dumps(entry) + '\n')
    root = tmp_path / 'reports'
    (root / 'baseline').mkdir(parents=True)
    record = root / 'baseline/rice-score.json'
    record.write_text(json.dumps({'status': 'scored', 'category': 'rice', 'seconds': 100.}))
    return ledger, root, record


def test_completed_reservation_releases_once_and_preserves_original(tmp_path):
    ledger, root, _ = setup_ledger(tmp_path)
    original = ledger.read_text().splitlines()[0]
    result = budget.reconcile(ledger, root, apply=True)
    assert result['budget_after_usd'] == pytest.approx(.13)
    assert ledger.read_text().splitlines()[0] == original
    assert budget.reconcile(ledger, root, apply=True)['completed_reservations_released'] == 0


def test_unfinished_call_keeps_full_envelope(tmp_path):
    ledger, root, record = setup_ledger(tmp_path)
    record.unlink()
    assert budget.reconcile(ledger, root, apply=True)['budget_after_usd'] == .63
    assert len(ledger.read_text().splitlines()) == 1


def test_settled_completion_cannot_be_silently_changed(tmp_path):
    ledger, root, record = setup_ledger(tmp_path)
    budget.reconcile(ledger, root, apply=True)
    record.write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        budget.reconcile(ledger, root)


def test_collecting_stale_controller_preserves_newer_history(tmp_path):
    ledger, root, _ = setup_ledger(tmp_path)
    stale = ledger.read_bytes()
    budget.reconcile(ledger, root, apply=True)
    complete = ledger.read_bytes()
    budget.merge_ledger(ledger, stale)
    assert ledger.read_bytes() == complete
    assert budget.reconcile(ledger, root)['budget_after_usd'] == pytest.approx(.13)


def test_git_line_ending_translation_does_not_invalidate_numeric_proof(tmp_path):
    ledger, root, record = setup_ledger(tmp_path)
    record.write_bytes(json.dumps({'status': 'scored', 'category': 'rice', 'seconds': 100.}, indent=2).encode())
    budget.reconcile(ledger, root, apply=True)
    record.write_bytes(record.read_bytes().replace(b'\n', b'\r\n'))
    assert budget.reconcile(ledger, root)['completed_reservations_released'] == 0
