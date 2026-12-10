"""Durable CPU LR2/CNN comparison after the verified two-fold A10 feature cache is ready."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_cache import head_image
from modal_head_common import fingerprint

app = modal.App('mvi-modal-head-pilot', image=head_image)
ROOT = baseline.REPO / 'reports/studies/modal'
LAUNCH = ROOT / 'head-experiment-launch.json'


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run_heads(cache_directory: str, payload: dict, output_directory: str) -> dict:
    import modal_head_training

    from inspector.utils.hashing import hash_file

    os.chdir('/workspace')
    result = modal_head_training.train(Path(cache_directory), payload, Path(output_directory))
    result['training_code_sha256'] = hash_file(modal_head_training.__file__)
    baseline.write_json(Path(output_directory) / 'result.json', result)
    baseline.results.commit()
    return json.loads(json.dumps(result))


@app.function(cpu=.125, memory=256, timeout=8100, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(cache_run: str, payload: dict, output_directory: str, rates: dict) -> dict:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / 'ledger.jsonl'
    if not ledger.exists():
        ledger.touch()
        baseline.reserve(ledger, category='controller', action='head-pilot',
                         hourly=.125 * rates['cpu_hour_cost'] + .25 * rates['mem_gib_hour_cost'],
                         seconds=8100, cap=payload['contract']['budget']['head_usd'])
    status = {'status': 'running', 'phase': 'waiting_for_cache', 'production_promotion': False}

    def persist():
        baseline.write_json(output / 'status.json', status)
        baseline.results.commit()

    persist()
    try:
        deadline = time.monotonic() + 6900
        while True:
            baseline.results.reload()
            cache = json.loads((Path('/results' + cache_run) / 'status.json').read_text())
            if cache['status'] == 'cache_ready':
                break
            if cache['status'] == 'failed':
                raise RuntimeError('feature cache failed; no head model was trained')
            if time.monotonic() > deadline:
                raise TimeoutError('feature cache not ready; no head model was trained')
            time.sleep(15)
        status.update(phase='training_and_evaluation', cache_key=cache['cache_key'])
        saved = output / 'result.json'
        if saved.exists():
            result = json.loads(saved.read_text())
        else:
            baseline.reserve(ledger, category=payload['contract']['category'], action='head-training',
                             hourly=4 * rates['cpu_hour_cost'] + 16 * rates['mem_gib_hour_cost'],
                             seconds=900, cap=payload['contract']['budget']['head_usd'])
            persist()
            result = run_heads.remote(cache['cache_directory'], payload, output_directory)
        status.update(status='completed', phase='pilot_results',
                      accuracy_improvement_established=False,
                      delta_aupro=result['rows'][payload['candidate']]['all']['aupro_005'] - result['rows']['lr2']['all']['aupro_005'],
                      delta_segf1=result['rows'][payload['candidate']]['all']['segf1_3sigma'] - result['rows']['lr2']['all']['segf1_3sigma'])
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(protocol_file: str = 'matched-head-pilot-v1.json'):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('the colocated CPU pilot is assigned to account 1')
    cache_launch = json.loads((ROOT / 'head-cache-launch.json').read_text())
    payload = cache_launch['payload']
    if protocol_file not in ('matched-head-pilot-v1.json', 'matched-head-cnn2-pilot-v1.json'):
        raise ValueError('only the two predeclared head protocols are allowed')
    contract = json.loads((baseline.REPO / 'configs/experiments/modal' / protocol_file).read_text())
    if any(payload['contract'][k] != contract[k] for k in ('features', 'category', 'seed')):
        raise ValueError('head protocol changed the shared features after cache generation started')
    payload['contract'] = contract
    candidate = next(k for k in contract['heads']['models'] if k != 'lr2')
    payload['candidate'] = candidate
    m00 = json.loads((ROOT / 'object-folds.json').read_text())
    if m00['manifest_hash'] != payload['m00_hash']:
        raise ValueError('M00 fold identity changed')
    payload['outer'] = m00['categories'][contract['category']]['test_objects']
    source = Path(__file__).read_bytes() + (baseline.REPO / 'scripts/modal_head_training.py').read_bytes()
    run_id = fingerprint({'cache_run': cache_launch['run_directory'], 'contract': contract,
                          'head_code_sha256': hashlib.sha256(source).hexdigest()})[:20]
    output_directory = f'/results/head-pilot-runs/{run_id}'
    live = modal.Workspace.from_context().billing.rates()
    rates = {k: float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost')}
    call = pipeline.spawn(cache_launch['run_directory'], payload, output_directory, rates)
    destination = LAUNCH if candidate == 'cnn5' else ROOT / 'head-cnn2-launch.json'
    baseline.write_json(destination, {'remote_directory': output_directory.removeprefix('/results'),
                                'function_call_id': call.object_id, 'contract': contract,
                                'cache_run': cache_launch['run_directory']})
    print(json.dumps({'run_directory': output_directory, 'call_id': call.object_id, 'head_cap_usd': .5}))


def collect(candidate='cnn5'):
    source = LAUNCH if candidate == 'cnn5' else ROOT / 'head-cnn2-launch.json'
    launch = json.loads(source.read_text())
    directory = launch['remote_directory']
    target = ROOT / ('head-pilot' if candidate == 'cnn5' else 'head-pilot-cnn2')
    for name in ('status', 'result', 'trained-heads'):
        try:
            data = b''.join(baseline.results.read_file(f'{directory}/{name}.json'))
        except FileNotFoundError:
            continue
        baseline.write_json(target / f'{name}.json', json.loads(data))
    ledger = b''.join(baseline.results.read_file(f'{directory}/ledger.jsonl'))
    ledger_name = 'head-training-ledger.jsonl' if candidate == 'cnn5' else 'head-training-cnn2-ledger.jsonl'
    (baseline.REPO / 'artifacts/modal' / ledger_name).write_bytes(ledger)
    print((target / 'status.json').read_text())


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', choices=('cnn5', 'cnn2'), default='cnn5')
    collect(parser.parse_args().candidate)
