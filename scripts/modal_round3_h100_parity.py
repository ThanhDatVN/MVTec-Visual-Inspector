"""Normal-map compatibility of H100 inference with frozen A100-fitted PCA."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_round2_common import reserve_call
from modal_round3_common import attempt

app = modal.App('mvi-round3-h100-parity', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/round3-h100-parity'


def compute(payload):
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import score, setup

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    model = setup(payload)
    if 'H100' not in torch.cuda.get_device_name():
        raise ValueError('exact H100 required')
    source_root = Path('/results' + payload['reference_directory'])
    rows = {}
    torch.cuda.reset_peak_memory_stats()
    for cat in payload['contract']['categories']:
        fit = payload['fits'][cat]
        path = source_root / cat / 'pca.npz'
        if hash_file(path) != fit['sha256'] or not verified(path, fit['key']):
            raise ValueError('frozen A100 PCA fit changed')
        with np.load(path, allow_pickle=False) as z:
            fitted = [(torch.as_tensor(z[f'mean{i}'].copy(), device='cuda'), torch.as_tensor(z[f'basis{i}'].copy(), device='cuda')) for i in range(2)]
        normal = payload['normal'][cat]
        records = []
        for source in normal['records'][:2]:
            identity = source['id']
            rgb = Path('/data/native-cnn') / cat / 'data' / identity
            expected = next(r for r in payload['manifests'][cat]['entries'] if r['id'] == identity)
            if expected['split'] != 'validation' or expected['label'] or hash_file(rgb) != expected['sha256']:
                raise ValueError('parity received changed/non-normal validation image')
            reference = source_root / source['path']
            if hash_file(reference) != source['sha256'] or not verified(reference, source['key']):
                raise ValueError('reference normal map changed')
            with np.load(reference, allow_pickle=False) as z:
                old = [z[f'layer{i}'].astype(np.float64) for i in range(2)]
            new, native = score(model, load_image(rgb), fitted, payload['contract'])
            new = [m.astype(np.float64) for m in new]
            if list(native) != source['native']:
                raise ValueError('normal native geometry differs')
            checks = []
            for a, b in zip(new, old):
                rms = float(np.sqrt(np.mean((a-b)**2)) / max(1e-12, np.sqrt(np.mean(b**2))))
                correlation = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
                bias = float(a.mean() / b.mean() - 1)
                passed = np.isfinite([rms, correlation, bias]).all() and rms <= .01 and correlation >= .999
                checks.append({'relative_rms': rms, 'pearson': correlation, 'mean_relative_bias': bias, 'passed': bool(passed)})
            records.append({'id': identity, 'native': list(native), 'layers': checks, 'passed': all(r['passed'] for r in checks)})
        rows[cat] = {'records': records, 'passed': all(r['passed'] for r in records)}
        del fitted
    return {'status': 'completed', 'passed': all(r['passed'] for r in rows.values()), 'categories': rows,
            'device': torch.cuda.get_device_name(), 'peak_vram_gib': torch.cuda.max_memory_allocated() / 2**30,
            'test_images_opened': 0, 'optimizer_steps': 0, 'accuracy_evaluated': False,
            'scope': 'Four normal images; compatibility of frozen PCA maps only, not anomaly accuracy equivalence'}


@app.function(gpu='H100!', cpu=4, memory=65536, timeout=240, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(payload, directory, hourly):
    row = attempt(payload, directory, 'h100-normal-map-parity', 240, hourly, lambda: compute(payload))
    baseline.write_json(Path(directory) / 'result.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=512, timeout=900, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    reserve_call(Path(directory) / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'], seconds=900, cap=.4)
    status = {'status': 'running', 'phase': 'normal_map_parity'}
    baseline.write_json(Path(directory) / 'status.json', status)
    baseline.results.commit()
    try:
        result = worker.remote(payload, directory, rates['gpu'])
        baseline.results.reload()
        status.update(status='completed', phase='result', passed=result['passed'])
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1200])
    baseline.write_json(Path(directory) / 'status.json', status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account3')
    prior = baseline.REPO / 'reports/studies/modal/dinov3-7b-map-pilot'
    old = json.loads((prior / 'launch.json').read_text())
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/round3-h100-parity-v1.json').read_text())
    names = ['modal_round3_h100_parity.py', 'modal_round3_common.py', 'modal_dinov3_7b_maps.py']
    payload = {'contract': cfg, 'prepared': old['payload']['prepared'], 'reference_directory': old['remote_directory'],
               'manifests': old['payload']['manifests'],
               'fits': {c: json.loads((prior / c / 'fit.json').read_text()) for c in cfg['categories']},
               'normal': {c: json.loads((prior / c / 'normal.json').read_text()) for c in cfg['categories']},
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if 15.36683340277778 + 7.25 + 1 > 24 or gross + 7.25 + 1 > 25 or (ROOT / 'launch.json').exists():
        raise ValueError('budget guard or duplicate launch')
    live = workspace.billing.rates()
    cpu, mem = float(live['cpu_hour_cost']), float(live['mem_gib_hour_cost'])
    rates = {'gpu': float(live['gpu_hour_cost_h100']) + 4 * cpu + 64 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = rates['gpu'] * 270 / 3600 + rates['controller'] * 930 / 3600
    if planned > .4:
        raise ValueError('planned slots exceed cap')
    directory = '/results/round3-h100-parity/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'gross_before_usd': gross})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': .4, 'planned_usd': planned}))
