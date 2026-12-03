"""Collect diagnostic metadata, audit accounting and verify completed app shutdown."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

import modal
from modal_baseline import results

ROOT = Path('reports/studies/modal/fusion-source-diagnostic')
MISSING = (FileNotFoundError, modal.exception.NotFoundError)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--app-id')
    args = parser.parse_args()
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    launch = json.loads((ROOT / 'launch.json').read_text())
    remote = launch['remote_directory']
    names = ['result.json', 'ledger.jsonl', *[c + '.json' for c in launch['payload']['contract']['categories']]]
    with suppress(*MISSING):
        names += ['attempts/' + Path(e.path).name for e in results.listdir(remote + '/attempts')]
    for name in names:
        try:
            raw = b''.join(results.read_file(remote + '/' + name))
        except MISSING:
            continue
        if name.endswith('.json'):
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                continue
        target = Path('artifacts/modal/fusion-source-diagnostic/ledger.jsonl') if name.endswith('.jsonl') else ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    if not args.final:
        print(json.dumps({'result_collected': (ROOT / 'result.json').exists()}))
        return
    result = json.loads((ROOT / 'result.json').read_text())
    if result['status'] != 'completed':
        raise ValueError('worker not completed')
    checks = {}
    for name, digest in launch['payload']['source_sha256'].items():
        checks['source:' + name] = hashlib.sha256((Path('scripts') / name).read_bytes()).hexdigest() == digest
    for name, digest in launch['payload']['receipts'].items():
        p = Path('reports/studies/modal/pca-native-fusion') / name
        checks['receipt:' + name] = hashlib.sha256(p.read_bytes()).hexdigest() == digest
    for cat, row in result['categories'].items():
        checks[cat + ':replay'] = all(e == 0 for errs in row['replay_absolute_errors'].values() for e in errs.values())
        checks[cat + ':identities'] = len({r['id'] for r in row['per_image']}) == row['images']
        counts = row['counts']
        checks[cat + ':partitions'] = all(counts['all'][k] == counts['regular'][k] + counts['shift'][k]
                                        == counts['normal'][k] + counts['anomalous'][k] for k in counts['all'])
        checks[cat + ':accounting'] = all(
            r['control_' + s] - r['cnn_' + s] == r['dino_extra_' + s]
            and r['candidate_' + s] - r['cnn_' + s] == r['pca_extra_' + s]
            and r['candidate_' + s] - r['control_' + s] == r['candidate_only_' + s] - r['control_only_' + s]
            for r in row['per_image'] for s in ('tp', 'fp'))
    if not all(checks.values()):
        raise ValueError('local metadata/accounting audit failed')
    (ROOT / 'artifact-audit.json').write_text(json.dumps({'passed': True, 'checks': checks,
         'scope': 'Local source/receipt consistency and exact pixel accounting. Private blob and GT SHA checks ran in worker.'}, indent=2))
    ledger = [json.loads(line) for line in Path('artifacts/modal/fusion-source-diagnostic/ledger.jsonl').read_text().splitlines()]
    timings = [json.loads(p.read_text()) for p in (ROOT / 'attempts').glob('*.json')]
    budget = {'cap_usd': launch['payload']['contract']['budget_usd'],
              'held_reservations_usd': sum(r['reserved_usd'] for r in ledger),
              'measured_active_usd': sum(r['seconds'] * r['hourly_usd'] / 3600 for r in timings),
              'attempts': timings, 'scope': 'Active CPU estimate excludes startup/build/storage/egress; not an invoice.'}
    (ROOT / 'budget-ledger.json').write_text(json.dumps(budget, indent=2))
    completed = modal.FunctionCall.from_id(launch['call_id']).get(timeout=0)
    if completed['status'] != 'completed' or not args.app_id:
        raise ValueError('final collection requires completed call and observed app ID')
    stopped = subprocess.run([sys.executable, '-m', 'modal', 'app', 'stop', args.app_id], capture_output=True, text=True, check=False)
    output = stopped.stdout + stopped.stderr
    if stopped.returncode and 'App is already stopped.' not in output:
        raise ValueError('could not verify app shutdown: ' + output[:500])
    apps = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
    apps = [a for a in apps if a['app_id'] == args.app_id]
    if any(int(a['tasks']) for a in apps):
        raise ValueError('diagnostic tasks remain active')
    receipt = {'account': 3, 'captured_at_utc': datetime.now(timezone.utc).isoformat(), 'apps': apps,
               'root_call_status': completed, 'shutdown': {'app_id': args.app_id, 'exit_code': stopped.returncode, 'output': output.strip()},
               'billing': dataclasses.asdict(modal.Workspace.from_context().billing.summary())}
    (ROOT / 'final-billing-and-apps.json').write_text(json.dumps(receipt, indent=2, default=str))
    print(json.dumps({'status': 'completed', 'audit': True, 'measured_active_usd': budget['measured_active_usd'], 'tasks': 0}))


if __name__ == '__main__':
    main()
