"""R11: native 7B PCA, primary branch replacement and fixed secondary bonus."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_native_normal_pilot import gate
from modal_round2_common import reserve_call
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-dinov3-7b-map-pilot', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/dinov3-7b-map-pilot'


def evaluate(cat, payload, directory):
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    for name, digest in payload['sources'].items():
        if hash_file(Path('/workspace/scripts') / name) != digest:
            raise ValueError('registered map/evaluation source changed')
    base = Path('/results' + payload['control_directory'])
    if hash_file(base / 'replay.json') != payload['control_replay_sha256']:
        raise ValueError('frozen control receipt changed')
    control = json.loads((base / 'replay.json').read_text())['categories'][cat]['records']
    new = {r['id']: r for r in json.loads((Path(directory) / cat / 'inference.json').read_text())['records']}
    if set(new) != {r['id'] for r in control}:
        raise ValueError('native7B/control identities differ')
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    names = ('cnn', 'control', 'pca', 'replacement', 'bounded')
    acc = {k: accumulators(control) for k in names}
    for i, row in enumerate(control):
        other = new[row['id']]
        paths = [base / row['path'], Path(directory) / other['path']]
        if row['native'] != other['native'] or row['label'] != other['label']:
            raise ValueError('native7B/control geometry or label differs')
        for p, r in zip(paths, (row, other)):
            if hash_file(p) != r['sha256'] or not verified(p, r['key']):
                raise ValueError('scored quarter map differs')
        with np.load(paths[0], allow_pickle=False) as z:
            maps = {'cnn': z['cnn'].copy(), 'control': z['control'].copy()}
        with np.load(paths[1], allow_pickle=False) as z:
            maps['pca'] = z['pca'].copy()
        if any(v.shape != maps['control'].shape or not np.isfinite(v).all() for v in maps.values()):
            raise ValueError('invalid quarter-native maps')
        maps['replacement'] = np.maximum(maps['cnn'], maps['pca'])
        b = maps['control']
        maps['bounded'] = b + .1 * np.minimum(np.maximum(maps['pca'] - 1, 0), 3) * (b >= 1)
        for name in names:
            add_scores(acc[name], maps[name], row, expected)
        if i % 40 == 0:
            print(f'{cat}:7B fixed-map scoring {i + 1}/{len(control)}', flush=True)
    metrics = {k: finish(a) for k, a in acc.items()}
    reference = payload['reference']['categories'][cat]['aupro_005']
    if any(abs(metrics[k][s] - reference[k][s]) > 1e-10 for k in ('cnn', 'control') for s in ('all', 'regular', 'shift')):
        raise ValueError('frozen native CNN/control metrics failed replay')
    baseline.write_json(Path(directory) / cat / 'evaluation.json', metrics)
    baseline.results.commit()
    return metrics


@app.function(gpu='A100-80GB', cpu=4, memory=65536, timeout=400, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    from modal_dinov3_7b_maps import compute

    return attempt(payload, directory, cat + '-normal', 400, hourly, lambda: compute(cat, 'validation', payload, directory))


@app.function(gpu='A100-80GB', cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    from modal_dinov3_7b_maps import compute

    return attempt(payload, directory, cat + '-public', 600, hourly, lambda: compute(cat, 'test_public', payload, directory))


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-score', 300, hourly, lambda: evaluate(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    folder = Path(directory)
    cfg = payload['contract']
    status, calls = {'status': 'running', 'phase': 'normal', 'production_promotion': False}, {}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.write_json(folder / 'calls.json', calls)
        baseline.results.commit()

    def call(function, name, *args):
        invocation = function.spawn(*args)
        calls[name], status['phase'] = invocation.object_id, name
        persist()
        result = invocation.get()
        baseline.results.reload()
        return result

    try:
        reserve_call(folder / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'], seconds=7200, cap=cfg['budget_usd'])
        persist()
        normals = [call(normal, c + '-normal', c, payload, directory, rates['gpu']) for c in cfg['categories']]
        if not all(n['passed'] for n in normals):
            status.update(status='completed', phase='stopped_normal_gate')
            persist()
            return status
        for cat in cfg['categories']:
            call(public, cat + '-public', cat, payload, directory, rates['gpu'])
        metrics = {c: call(score, c + '-score', c, payload, directory, rates['cpu']) for c in cfg['categories']}
        primary, secondary = (gate(metrics, cfg['gate'], 'control', c) for c in ('replacement', 'bounded'))
        result = {'status': 'completed', 'categories': metrics, 'primary_gate': primary, 'secondary_gate': secondary,
                  'production_promotion': False, 'masks_generated': 0}
        baseline.write_json(folder / 'result.json', result)
        status.update(status='completed', phase='native7B_two_category_development_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1000])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account3')
    prior = baseline.REPO / 'reports/studies/modal'
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/dinov3-7b-map-pilot-v1.json').read_text())
    profile = json.loads((prior / 'dinov3-7b-normal-profile/launch.json').read_text())
    if not json.loads((prior / 'dinov3-7b-normal-profile/query-profile.json').read_text())['passed']:
        raise ValueError('native7B normal feasibility failed')
    prepared = json.loads((prior / 'dinov3-7b-normal-profile/query-prepare.json').read_text())
    old = json.loads((prior / 'native-whitened-knn/launch.json').read_text())['payload']
    names = ['modal_dinov3_7b_maps.py', 'modal_dinov3_7b_pilot.py', 'modal_streaming_moments.py',
             'modal_native_normal_pilot.py', 'modal_pca_native_fusion.py', 'modal_pca_native_fusion_report.py']
    payload = {'contract': cfg, 'prepared': prepared, 'profile_directory': profile['remote_directory'],
               'native_directory': old['native_directory'], 'manifests': old['manifests'],
               'normal_ids': {c: old['native_info'][c]['banks']['native']['normal_ids'] for c in cfg['categories']},
               'control_directory': old['control_directory'], 'control_replay_sha256': old['control_replay_sha256'],
               'reference': old['reference'], 'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    if cfg['prior_account_caps_usd'] + cfg['budget_usd'] > cfg['account_allocation_usd'] or float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('account budget exceeded')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a100_80gb'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 64 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 2 * rates['gpu'] * (430 + 630) / 3600 + 2 * rates['cpu'] * 330 / 3600 + rates['controller'] * 7230 / 3600
    if planned > cfg['budget_usd'] or (ROOT / 'launch.json').exists():
        raise ValueError('registered slots exceed cap or existing launch requires inspection')
    directory = '/results/dinov3-7b-map-pilot/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_reservations_usd': planned})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': cfg['budget_usd'], 'planned_usd': planned}))
