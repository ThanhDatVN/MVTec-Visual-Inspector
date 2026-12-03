"""Read-only trained-pilot receipts; optional terminal billing/task snapshot."""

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

ROOT = Path('reports/studies/modal/vector-residual-fit')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use the account-3 environment launcher')
    launch = json.loads((ROOT / 'launch.json').read_text())
    # Match the actual volume binding; no data or model upload is performed.
    from modal_baseline import results

    volume = results
    directory = launch['remote_directory']
    paths = ['status.json', 'prepare.json', 'result.json', 'calls.json', 'ledger.jsonl', 'can/normal-coverage.json']
    for cat in launch['payload']['contract']['categories']:
        paths += [f'{cat}-{s}.json' for s in ('cache', 'train', 'infer', 'evaluate')]
        paths += [f'{cat}/{name}.json' for name in (
            'cache', 'bank-metadata', 'training-progress', 'fitted-weights', 'calibration',
            'scalar-calibration-curves', 'vector-calibration-curves', 'trained',
            'public-inference', 'checkpoint-latest')]
    with suppress(FileNotFoundError):
        paths += ['attempts/' + Path(e.path).name for e in volume.listdir(directory + '/attempts')]
    collected = []
    for name in paths:
        try:
            raw = b''.join(volume.read_file(directory + '/' + name))
        except FileNotFoundError:
            continue
        if name.endswith('.json'):
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                continue
        target = Path('artifacts/modal/vector-residual-fit/ledger.jsonl') if name.endswith('.jsonl') else ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        collected.append(name)
    status = json.loads((ROOT / 'status.json').read_text())
    if args.final:
        if status['status'] != 'completed':
            raise ValueError('pipeline must reach a terminal completed state before final snapshot')
        apps = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
        apps = [a for a in apps if a['description'] in ('mvi-vector-residual-fit', 'mvi-vector-normal-coverage')]
        if not apps or any(int(a['tasks']) for a in apps):
            raise ValueError('trained pilot still has active tasks; collect again after shutdown')
        receipt = {'account': 3, 'captured_at_utc': datetime.now(timezone.utc).isoformat(),
                   'billing': dataclasses.asdict(modal.Workspace.from_context().billing.summary()), 'apps': apps}
        (ROOT / 'final-billing-and-apps.json').write_text(json.dumps(receipt, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'status': status, 'metadata_files_collected': len(collected), 'final': args.final}))


if __name__ == '__main__':
    main()
