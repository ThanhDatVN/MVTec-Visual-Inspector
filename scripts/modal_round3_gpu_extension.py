"""Extend the frozen normal 7B cost probe to exact A100-40GB and H100 hardware."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import reserve_call
from modal_round3_common import attempt
from modal_round3_gpu_cost import compute

app = modal.App('mvi-round3-gpu-extension', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/round3-gpu-extension'


@app.function(gpu='A100-40GB', cpu=4, memory=65536, timeout=180, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def a100_40(payload, directory, hourly):
    row = attempt(payload, directory, 'a100-40gb', 180, hourly, lambda: compute(payload, hourly))
    if '40GB' not in row['device']:
        raise ValueError('exact A100-40GB hardware was not observed')
    baseline.write_json(Path(directory) / 'a100-40gb.json', row)
    baseline.results.commit()
    return row


@app.function(gpu='H100!', cpu=4, memory=65536, timeout=180, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def h100(payload, directory, hourly):
    row = attempt(payload, directory, 'h100', 180, hourly, lambda: compute(payload, hourly))
    if 'H100' not in row['device']:
        raise ValueError('exact H100 hardware was not observed')
    baseline.write_json(Path(directory) / 'h100.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=512, timeout=900, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    reserve_call(Path(directory) / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'], seconds=900, cap=.5)
    status = {'status': 'running', 'phase': 'a100-40gb'}
    baseline.write_json(Path(directory) / 'status.json', status)
    baseline.results.commit()
    try:
        first = a100_40.remote(payload, directory, rates['a100_40gb'])
        baseline.results.reload()
        status['phase'] = 'h100'
        baseline.write_json(Path(directory) / 'status.json', status)
        baseline.results.commit()
        second = h100.remote(payload, directory, rates['h100'])
        baseline.results.reload()
        row = {'status': 'completed', 'passed': first['passed'] and second['passed'], 'a100_40gb': first, 'h100': second,
               'a100_80gb_reference': payload['reference']['a100'], 'a10_reference': payload['reference']['a10'],
               'test_images_opened': 0, 'accuracy_evaluated': False,
               'cross_gpu_feature_or_accuracy_equivalence_established': False}
        baseline.write_json(Path(directory) / 'result.json', row)
        status.update(status='completed', phase='result', passed=row['passed'])
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1200])
    baseline.write_json(Path(directory) / 'status.json', status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account3')
    prior = baseline.REPO / 'reports/studies/modal/round3-gpu-cost'
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/round3-gpu-extension-v1.json').read_text())
    old = json.loads((prior / 'launch.json').read_text())
    result = json.loads((prior / 'result.json').read_text())
    if not result['passed']:
        raise ValueError('base normal cost probe did not pass')
    payload = {k: v for k, v in old['payload'].items() if k not in ('identity', 'contract')}
    payload.update(contract=cfg, reference=result)
    payload['sources'][Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if 15.36683340277778 + 6.85 + 1 > 24 or gross + 6.85 + 1 > 25 or (ROOT / 'launch.json').exists():
        raise ValueError('budget guard or duplicate launch')
    live = workspace.billing.rates()
    overhead = 4 * float(live['cpu_hour_cost']) + 64 * float(live['mem_gib_hour_cost'])
    rates = {'a100_40gb': float(live['gpu_hour_cost_a100_40gb']) + overhead,
             'h100': float(live['gpu_hour_cost_h100']) + overhead,
             'controller': .125 * float(live['cpu_hour_cost']) + .5 * float(live['mem_gib_hour_cost'])}
    planned = (rates['a100_40gb'] + rates['h100']) * 210 / 3600 + rates['controller'] * 930 / 3600
    if planned > .5:
        raise ValueError('planned slots exceed cap')
    directory = '/results/round3-gpu-extension/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'gross_before_usd': gross})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': .5, 'planned_usd': planned}))
