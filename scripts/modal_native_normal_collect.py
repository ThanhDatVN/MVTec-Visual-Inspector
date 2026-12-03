"""Read-only receipt collection and explicit shutdown for native normal studies."""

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

ROOT = Path('reports/studies/modal/native-normal-models')
MISSING = (FileNotFoundError, modal.exception.NotFoundError)


def main():
    global ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('fit', 'query'), required=True)
    parser.add_argument('--study', choices=('normal-models', 'whitened-knn', '7b-profile', '7b-maps'), default='normal-models')
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--app-id')
    args = parser.parse_args()
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    if args.study == 'whitened-knn':
        ROOT = Path('reports/studies/modal/native-whitened-knn')
        if args.phase != 'query':
            raise ValueError('whitened KNN reuses the existing fit')
    if args.study == '7b-profile':
        ROOT = Path('reports/studies/modal/dinov3-7b-normal-profile')
    if args.study == '7b-maps':
        ROOT = Path('reports/studies/modal/dinov3-7b-map-pilot')
    artifact_root = Path('artifacts/modal') / ROOT.name
    launch_name = 'launch.json' if args.study != 'normal-models' else args.phase + '-launch.json'
    launch = json.loads((ROOT / launch_name).read_text())
    remote = launch['remote_directory']
    names = ['result.json', 'ledger.jsonl']
    if args.phase == 'query':
        names += ['status.json', 'calls.json', 'standalone.json']
    if args.study == '7b-profile':
        names = ['status.json', 'calls.json', 'prepare.json', 'profile.json', 'ledger.jsonl']
    else:
        for cat in launch['payload']['contract']['categories']:
            names += [cat + '/' + n + '.json' for n in (('fit',) if args.phase == 'fit' else ('normal', 'inference', 'evaluation', 'fusion'))]
            if args.study == '7b-maps':
                names.append(cat + '/fit.json')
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
        if name.endswith('.jsonl'):
            target = artifact_root / (args.phase + '-ledger.jsonl')
        elif name.startswith('attempts/'):
            target = ROOT / (args.phase + '-attempts') / Path(name).name
        elif '/' not in name:
            target = ROOT / (args.phase + '-' + name)
        else:
            target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    status_path = ROOT / (args.phase + '-status.json')
    result_path = ROOT / (args.phase + '-result.json')
    status = json.loads((status_path if status_path.exists() else result_path).read_text()) if status_path.exists() or result_path.exists() else {'status': 'pending'}
    if args.final:
        completed = modal.FunctionCall.from_id(launch['call_id']).get(timeout=0)
        if completed['status'] not in ('completed', 'failed') or not args.app_id:
            raise ValueError('final snapshot needs a finished call and observed app ID')
        stopped = subprocess.run([sys.executable, '-m', 'modal', 'app', 'stop', args.app_id], capture_output=True, text=True, check=False)
        output = stopped.stdout + stopped.stderr
        if stopped.returncode and 'App is already stopped.' not in output:
            raise ValueError('could not verify app shutdown: ' + output[:500])
        apps = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
        apps = [a for a in apps if a['app_id'] == args.app_id]
        if any(int(a['tasks']) for a in apps):
            raise ValueError('study tasks remain active')
        sources = launch['payload'].get('sources', {'modal_dinov3_7b_profile.py': launch['payload'].get('worker_sha256')})
        checks = {name: hashlib.sha256((Path('scripts') / name).read_bytes()).hexdigest() == digest for name, digest in sources.items()}
        if not all(checks.values()):
            raise ValueError('registered source changed')
        receipt = {'captured_at_utc': datetime.now(timezone.utc).isoformat(), 'account': 3, 'apps': apps,
                   'root_call_status': completed, 'source_checks': checks,
                   'shutdown': {'app_id': args.app_id, 'exit_code': stopped.returncode, 'output': output.strip()},
                   'billing': dataclasses.asdict(modal.Workspace.from_context().billing.summary())}
        (ROOT / (args.phase + '-final-billing-and-apps.json')).write_text(json.dumps(receipt, indent=2, default=str))
        ledger = [json.loads(s) for s in (artifact_root / (args.phase + '-ledger.jsonl')).read_text().splitlines()]
        timings = [json.loads(p.read_text()) for p in (ROOT / (args.phase + '-attempts')).glob('*.json')]
        prior = launch.get('prior_budget', {})
        timings = list({json.dumps(r, sort_keys=True): r for r in prior.get('attempts', []) + timings}.values())
        budget = {'cap_usd': launch['payload']['contract']['budget_usd'],
                  'held_reservations_usd': sum(r['reserved_usd'] for r in ledger) + prior.get('held_reservations_usd', 0),
                  'measured_active_usd': {s: sum(r['seconds'] * r['hourly_usd'] / 3600 for r in timings if r['status'] == s) for s in ('completed', 'failed')},
                  'attempts': timings, 'scope': 'Worker active estimate excludes controller, startup/build, storage and egress; not an invoice.'}
        (ROOT / (args.phase + '-budget-ledger.json')).write_text(json.dumps(budget, indent=2))
    print(json.dumps({'phase': args.phase, 'status': status.get('status'), 'step': status.get('phase'),
                      'result_collected': result_path.exists()}))


if __name__ == '__main__':
    main()
