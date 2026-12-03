"""Matched normal-only 7B GPU cost/precision feasibility; no anomaly metrics."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import reserve_call
from modal_round3_common import attempt

app = modal.App('mvi-round3-gpu-cost', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/round3-gpu-cost'


def compute(payload, hourly):
    import torch
    from modal_dinov3_7b_maps import features, setup
    from modal_streaming_moments import merge_moments

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    source = payload['source']
    path = Path('/data/native-cnn/wallplugs/data') / source['id']
    if '/train/good/' not in source['id'] or hash_file(path) != source['sha256']:
        raise ValueError('cost profile received changed/non-normal RGB')
    image = load_image(path)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = setup(payload)
    torch.cuda.synchronize()
    loading = time.perf_counter() - started
    features(model, image[:256, :256])
    torch.cuda.synchronize()
    timings = []
    for _ in range(3):
        started = time.perf_counter()
        output, grid, native, padded = features(model, image)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - started)
        del output
    output, _, _, _ = features(model, image)
    torch.cuda.synchronize()
    started = time.perf_counter()
    fit_checks = []
    # A one-normal-image numerical/compute probe, never an accuracy model.
    for values in output:
        count, mean, m2 = merge_moments(None, values.double())
        cov = m2 / (count - 1)
        eigenvalues, vectors = torch.linalg.eigh(cov)
        eigenvalues, vectors = eigenvalues.flip(0).clamp_min(0), vectors.flip(1)
        rank = int(torch.searchsorted(eigenvalues.cumsum(0) / eigenvalues.sum(), torch.tensor(.99, device='cuda', dtype=torch.float64))) + 1
        basis = vectors[:, :rank].contiguous()
        ortho = float((basis.T @ basis - torch.eye(rank, device='cuda', dtype=torch.float64)).abs().max())
        probe = basis[:, 0] * .37 + vectors[:, rank] * .5
        residual = float((probe - (probe @ basis) @ basis.T).square().sum())
        fit_checks.append({'normal_tokens': count, 'rank': rank, 'orthogonality_error': ortho, 'probe_expected_025': residual})
        if max(ortho, abs(residual - .25)) > 1e-8:
            raise ValueError('float64 PCA precision probe failed')
        del mean, m2, cov, eigenvalues, vectors, basis
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2**30
    median = statistics.median(timings)
    return {'status': 'completed', 'passed': all(torch.isfinite(v).all().item() for v in output),
            'device': torch.cuda.get_device_name(), 'native': list(native), 'padded': list(padded), 'grid': list(grid),
            'model_loading_seconds': loading, 'forward_seconds': timings, 'median_forward_seconds': median,
            'one_normal_pca_probe_seconds': fit_seconds, 'peak_allocated_vram_gib': peak, 'pca_checks': fit_checks,
            'hourly_usd': hourly, 'steady_forward_usd_per_image': median * hourly / 3600,
            'test_images_opened': 0, 'accuracy_evaluated': False, 'optimizer_steps': 0,
            'scope': 'Three repeated forwards of one normal frame; includes no storage/build/controller in per-image estimate; PCA probe fits one image only'}


@app.function(gpu='A10', cpu=4, memory=65536, timeout=300, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def a10(payload, directory, hourly):
    row = attempt(payload, directory, 'a10', 300, hourly, lambda: compute(payload, hourly))
    baseline.write_json(Path(directory) / 'a10.json', row)
    baseline.results.commit()
    return row


@app.function(gpu='A100-80GB', cpu=4, memory=65536, timeout=120, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def a100(payload, directory, hourly):
    row = attempt(payload, directory, 'a100', 120, hourly, lambda: compute(payload, hourly))
    baseline.write_json(Path(directory) / 'a100.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=512, timeout=900, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    reserve_call(Path(directory) / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'], seconds=900, cap=.35)
    status = {'status': 'running', 'phase': 'a10'}
    baseline.write_json(Path(directory) / 'status.json', status)
    baseline.results.commit()
    try:
        first = a10.remote(payload, directory, rates['a10'])
        baseline.results.reload()
        status['phase'] = 'a100'
        baseline.write_json(Path(directory) / 'status.json', status)
        baseline.results.commit()
        second = a100.remote(payload, directory, rates['a100'])
        baseline.results.reload()
        row = {'status': 'completed', 'passed': first['passed'] and second['passed'], 'a10': first, 'a100': second,
               'a10_over_a100_forward_time': first['median_forward_seconds'] / second['median_forward_seconds'],
               'a10_over_a100_forward_cost': first['steady_forward_usd_per_image'] / second['steady_forward_usd_per_image'],
               'test_images_opened': 0, 'accuracy_evaluated': False}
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
    root = baseline.REPO / 'reports/studies/modal'
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/round3-gpu-cost-v1.json').read_text())
    native = json.loads((root / 'native-cnn-pilot/launch.json').read_text())
    info = json.loads((root / 'native-cnn-pilot/wallplugs-inference.json').read_text())
    identity = info['banks']['native']['normal_ids'][0]
    source = next(r for r in native['payload']['manifests']['wallplugs']['entries'] if r['id'] == identity)
    prepared = json.loads((root / 'dinov3-7b-map-pilot/launch.json').read_text())['payload']['prepared']
    names = ['modal_round3_gpu_cost.py', 'modal_round3_common.py', 'modal_dinov3_7b_maps.py', 'modal_streaming_moments.py']
    payload = {'contract': cfg, 'prepared': prepared, 'source': source,
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if 15.36683340277778 + 6 + .35 + 1 > 24 or gross + 6 + .35 + 1 > 25 or (ROOT / 'launch.json').exists():
        raise ValueError('budget guard or duplicate launch')
    live = workspace.billing.rates()
    cpu, mem = float(live['cpu_hour_cost']), float(live['mem_gib_hour_cost'])
    rates = {'a10': float(live['gpu_hour_cost_a10g']) + 4 * cpu + 64 * mem,
             'a100': float(live['gpu_hour_cost_a100_80gb']) + 4 * cpu + 64 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = rates['a10'] * 330 / 3600 + rates['a100'] * 150 / 3600 + rates['controller'] * 930 / 3600
    if planned > .35:
        raise ValueError('planned slots exceed cap')
    directory = '/results/round3-gpu-cost/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'gross_before_usd': gross})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': .35, 'planned_usd': planned}))
