"""Collect bounded Round 3 metadata; verify source identities and stop finished apps."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import modal
from modal_baseline import results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--app-id')
    args = parser.parse_args()
    if Path(args.study).name != args.study:
        raise ValueError('study must be a directory name')
    root = Path('reports/studies/modal') / args.study
    launch = json.loads((root / 'launch.json').read_text())
    account = int(launch['payload']['contract']['account'])
    if os.environ.get('MVI_MODAL_ACCOUNT') != str(account):
        raise ValueError('wrong account')
    remote = launch['remote_directory']
    names = []
    for entry in results.listdir(remote, recursive=True):
        name = entry.path.removeprefix(remote.lstrip('/') + '/').removeprefix(remote + '/')
        if not name.endswith(('.json', '.jsonl')) or '..' in Path(name).parts:
            continue
        if any(p in Path(name).parts for p in ('pairs', 'validation', 'test_public', 'maps', 'normal-candidates', 'image-checkpoints')):
            continue  # Per-image marker sidecars stay private with the map/feature blobs.
        names.append(name)

    def download(name):
        raw = b''.join(results.read_file(remote + '/' + name))
        if name.endswith('.json'):
            json.loads(raw)
        target = (Path('artifacts/modal') / args.study / name) if name.endswith('.jsonl') else root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        count = sum(pool.map(download, names))
    status_path = root / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {'status': 'pending'}
    if args.final:
        result = modal.FunctionCall.from_id(launch['call_id']).get(timeout=0)
        if result['status'] not in ('completed', 'failed') or not args.app_id:
            raise ValueError('final collection needs a finished call and observed app ID')
        stopped = subprocess.run([sys.executable, '-m', 'modal', 'app', 'stop', args.app_id], capture_output=True, text=True, check=False)
        output = stopped.stdout + stopped.stderr
        if stopped.returncode and 'App is already stopped.' not in output:
            raise ValueError('shutdown not verified: ' + output[:500])
        apps = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
        apps = [a for a in apps if a['app_id'] == args.app_id]
        if any(int(a['tasks']) for a in apps):
            raise ValueError('tasks remain active')
        sources = {**launch['payload']['sources'], **launch.get('execution_sources', {})}
        checks = {n: hashlib.sha256((Path('scripts') / n).read_bytes()).hexdigest() == h for n, h in sources.items()}
        if not all(checks.values()):
            raise ValueError('registered source changed')
        receipt = {'captured_at_utc': datetime.now(timezone.utc).isoformat(), 'account': account,
                   'root_call_id': launch['call_id'], 'root_call': result, 'apps': apps, 'source_checks': checks,
                   'shutdown': {'app_id': args.app_id, 'exit_code': stopped.returncode, 'output': output.strip()},
                   'billing': dataclasses.asdict(modal.Workspace.from_context().billing.summary())}
        (root / 'final-billing-and-apps.json').write_text(json.dumps(receipt, indent=2, default=str))
        ledger = [json.loads(s) for s in (Path('artifacts/modal') / args.study / 'ledger.jsonl').read_text().splitlines()]
        attempts = [json.loads(p.read_text()) for p in (root / 'attempts').glob('*.json')]
        attempt_actions = {p.stem for p in (root / 'attempts').glob('*.json')}
        stages = {r['stage'] for r in attempts}
        unmatched = [r for r in ledger if 'controller' not in r['action'] and r['action'] not in attempt_actions and r['action'] not in stages]
        budget = {'cap_usd': launch['payload']['contract']['budget_usd'],
                  'held_reservations_usd': sum(r['reserved_usd'] for r in ledger), 'attempts': attempts,
                  'reservations_without_attempt_receipt': unmatched,
                  'measured_active_usd': {s: sum(r['seconds'] * r['hourly_usd'] / 3600 for r in attempts if r['status'] == s) for s in ('completed', 'failed')},
                  'scope': 'Worker active estimate excludes controller, startup/build, storage and egress; not an invoice.'}
        (root / 'budget-ledger.json').write_text(json.dumps(budget, indent=2))
    print(json.dumps({'study': args.study, 'metadata_files': count, 'status': status.get('status'), 'phase': status.get('phase')}))


if __name__ == '__main__':
    main()
