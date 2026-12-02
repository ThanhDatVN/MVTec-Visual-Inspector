"""Durable, sequential M02 controller; reserve every call before spending compute.

Start: modal run --detach scripts/modal_baseline_batch.py
Collect: python scripts/modal_baseline_batch.py (both through modal_env.py, account 1).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as worker

app = modal.App('mvi-modal-baseline-batch', image=worker.image).include(worker.app)
LAUNCH = worker.REPO / 'reports/studies/modal/baseline-launch.json'


@app.function(cpu=.125, memory=256, timeout=25200, volumes=worker.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(run_id: str, bundles: list[dict], cfg: dict, rates: dict, history: list[dict]) -> dict:
    directory = Path('/results/baseline-controller') / run_id
    directory.mkdir(parents=True, exist_ok=True)
    ledger = directory / 'ledger.jsonl'
    if not ledger.exists():
        ledger.write_text(''.join(json.dumps(e) + '\n' for e in history))
        worker.reserve(ledger, category='controller', action='run',
                       hourly=.125 * rates['cpu_hour_cost'] + .25 * rates['mem_gib_hour_cost'],
                       seconds=25200, cap=cfg['cap_usd'])
    status = {'run_id': run_id, 'status': 'running', 'requested': [b['category'] for b in bundles],
              'completed': [], 'v6_learned_head_reproduced': False}

    def persist():
        worker.write_json(directory / 'status.json', status)
        worker.results.commit()

    persist()
    cpu_hourly = 4 * rates['cpu_hour_cost'] + 16 * rates['mem_gib_hour_cost']
    gpu_hourly = rates['gpu_hour_cost_a10g'] + 4 * rates['cpu_hour_cost'] + 32 * rates['mem_gib_hour_cost']
    try:
        for bundle in bundles:
            cat = bundle['category']
            for action, hourly, timeout, function, args in (
                ('prepare', cpu_hourly, 600, worker.prepare_category,
                 (cat, bundle['archive_sha256'], bundle['manifest_hash'])),
                ('score', gpu_hourly, 1800, worker.score_category, (cat,)),
                ('evaluate', cpu_hourly, 600, worker.evaluate_category, (cat,)),
            ):
                status.update(category=cat, action=action)
                record_path = directory / f'{cat}-{action}.json'
                if record_path.exists():
                    record = json.loads(record_path.read_text())
                else:
                    worker.reserve(ledger, category=cat, action=action, hourly=hourly,
                                   seconds=timeout, cap=cfg['cap_usd'])
                    persist()
                    record = function.remote(*args)
                    worker.write_json(record_path, record)
                    persist()
                if action == 'evaluate':
                    status['completed'].append(cat)
                    if not record['numeric_gate']:
                        status.update(status='numeric_gate_failed', numeric_gate=False)
                        persist()
                        return status
            persist()
        status.update(status='completed', numeric_gate=True)
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('M02 is assigned to account 1')
    root = worker.REPO / 'artifacts/modal/baseline'
    all_bundles = json.loads((root / 'bundles.json').read_text())
    cfg = json.loads((root / f"{all_bundles[0]['category']}.json").read_text())['config']
    remaining = []
    for bundle in all_bundles:
        saved = worker.OUT / f"{bundle['category']}-evaluate.json"
        if saved.exists():
            record = json.loads(saved.read_text())
            if not record['numeric_gate']:
                raise ValueError('resolve the failed component gate before launching more categories')
        else:
            remaining.append(bundle)
    if not remaining:
        print('All component categories are already evaluated.')
        return
    identity = {'bundles': remaining, 'config': cfg,
                'worker_sha256': hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest(),
                'controller_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    for bundle in remaining:
        with worker.data.batch_upload(force=True) as batch:
            batch.put_file(root / f"{bundle['category']}.tar", f"/baseline-bundles/{bundle['category']}.tar")
    history_path = root / 'ledger.jsonl'
    history = [json.loads(line) for line in history_path.read_text().splitlines()] if history_path.exists() else []
    live = modal.Workspace.from_context().billing.rates()
    rates = {key: float(live[key]) for key in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g')}
    call = pipeline.spawn(run_id, remaining, cfg, rates, history)
    worker.write_json(LAUNCH, {'run_id': run_id, 'function_call_id': call.object_id,
                              'remote_directory': f'/baseline-controller/{run_id}',
                              'requested': [b['category'] for b in remaining], 'cap_usd': cfg['cap_usd']})
    print(json.dumps(json.loads(LAUNCH.read_text()), indent=2))


def collect() -> None:
    from modal_budget_reconcile import merge_ledger

    launch = json.loads(LAUNCH.read_text())
    directory = launch['remote_directory']

    def read(name):
        return b''.join(worker.results.read_file(f'{directory}/{name}'))

    status = json.loads(read('status.json'))
    worker.write_json(worker.OUT / 'batch-status.json', status)
    for cat in launch['requested']:
        for action in ('prepare', 'score', 'evaluate'):
            name = f'{cat}-{action}.json'
            try:
                record = json.loads(read(name))
            except FileNotFoundError:
                continue
            worker.write_json(worker.OUT / name, record)
    merge_ledger(worker.REPO / 'artifacts/modal/baseline/ledger.jsonl', read('ledger.jsonl'))
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    collect()
