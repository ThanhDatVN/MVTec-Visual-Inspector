"""Read-only PCA pilot collection, including workers that have no attempt receipt yet."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

import modal
from modal_baseline import results

ROOT = Path('reports/studies/modal/subspace-map-pilot')
MISSING = (FileNotFoundError, modal.exception.NotFoundError)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use the account-3 launcher')
    launch = json.loads((ROOT / 'launch.json').read_text())
    remote = launch['remote_directory']
    paths = ['status.json', 'calls.json', 'result.json', 'ledger.jsonl']
    for cat in launch['contract']['categories']:
        paths += [f'{cat}-result.json', f'{cat}/normalizer.json', f'{cat}/inference.json']
    with suppress(*MISSING):
        paths += ['attempts/' + Path(e.path).name for e in results.listdir(remote + '/attempts')]
    for name in paths:
        try:
            raw = b''.join(results.read_file(remote + '/' + name))
        except MISSING:
            continue
        if name.endswith('.json'):
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                continue
        target = Path('artifacts/modal/subspace-map-pilot/ledger.jsonl') if name.endswith('.jsonl') else ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    status = json.loads((ROOT / 'status.json').read_text())
    if args.final:
        if status['status'] != 'completed':
            raise ValueError('PCA pipeline has not completed')
        apps = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
        apps = [a for a in apps if a['description'] == 'mvi-subspace-map-pilot']
        if not apps or any(int(a['tasks']) for a in apps):
            raise ValueError('PCA tasks are still active')
        receipt = {'account': 3, 'captured_at_utc': datetime.now(timezone.utc).isoformat(), 'apps': apps,
                   'billing': dataclasses.asdict(modal.Workspace.from_context().billing.summary())}
        (ROOT / 'final-billing-and-apps.json').write_text(json.dumps(receipt, indent=2, default=str), encoding='utf-8')
    print(json.dumps(status))


if __name__ == '__main__':
    main()
