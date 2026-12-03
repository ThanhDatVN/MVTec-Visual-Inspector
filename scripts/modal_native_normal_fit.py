"""Bounded CPU fit of native CNN global/local PCA and OAS; no test access."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import reserve_call
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-native-normal-fit', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/native-normal-models'


def fit(cat, payload, directory):
    import numpy as np
    from modal_native_normal_models import cluster_normal, fit_oas, fit_pca

    from inspector.utils.hashing import hash_file

    cfg = payload['contract']
    for name, digest in payload['sources'].items():
        if hash_file(Path('/workspace/scripts') / name) != digest:
            raise ValueError('registered normal scorer changed')
    old = payload['native_info'][cat]['banks']['native']
    source = Path('/results' + payload['native_directory']) / cat / 'native'
    if hash_file(source / 'bank.npz') != old['bank_sha256']:
        raise ValueError('R3 normal bank changed')
    candidates, receipts = [], []
    for identity in old['normal_ids']:
        path = source / 'normal-candidates' / (fingerprint(identity)[:24] + '.npz')
        key = fingerprint({'bank_key': old['key'], 'id': identity})
        if not verified(path, key):
            raise ValueError('normal candidate checkpoint incomplete')
        with np.load(path, allow_pickle=False) as z:
            rows = z['features'].copy()
        if rows.shape != (1024, 512) or not np.isfinite(rows).all():
            raise ValueError('normal descriptors differ from registered geometry')
        candidates.append(rows)
        receipts.append({'id': identity, 'sha256': hash_file(path)})
    x = np.concatenate(candidates)
    with np.load(source / 'bank.npz', allow_pickle=False) as z:
        if not np.array_equal(x[z['candidate_indices']], z['bank']):
            raise ValueError('pooled descriptors do not reconstruct the R3 bank')
    arrays = {}
    mu, basis, values, global_checks = fit_pca(x, cfg['explained_variance'])
    arrays.update(global_mu=mu, global_basis=basis, global_values=values)
    mu, whiten, cov, oas_checks = fit_oas(x)
    arrays.update(oas_mu=mu, oas_whitener=whiten, oas_covariance=cov)
    centers, labels, indices = cluster_normal(x, cfg['clusters'], cfg['kmeans_subset'], cfg['kmeans_iterations'], cfg['seed'])
    counts = np.bincount(labels, minlength=cfg['clusters']).tolist()
    passed = min(counts) >= cfg['minimum_cluster_samples']
    local_checks = []
    if passed:
        for k in range(cfg['clusters']):
            mu, basis, values, checks = fit_pca(x[labels == k], cfg['explained_variance'])
            arrays.update({f'local_mu{k}': mu, f'local_basis{k}': basis, f'local_values{k}': values})
            local_checks.append(checks)
    arrays.update(centers=centers, cluster_labels=labels, kmeans_subset_indices=indices)
    folder = Path(directory) / cat
    key = fingerprint({'payload': payload['identity'], 'cat': cat, 'candidates': receipts})
    save_npz(folder / 'fit.npz', arrays, key)
    result = {'status': 'completed', 'passed': passed, 'reason': 'passed' if passed else 'undercovered_cluster',
              'normal_originals': len(receipts), 'normal_vectors': len(x), 'dimensions': x.shape[1],
              'cluster_counts': counts, 'global': global_checks, 'local': local_checks, 'oas': oas_checks,
              'fit_key': key, 'fit_sha256': hash_file(folder / 'fit.npz'), 'candidates': receipts,
              'test_images_opened': 0, 'validation_images_opened': 0, 'gpu_calls': 0, 'optimizer_steps': 0}
    baseline.write_json(folder / 'fit.json', result)
    baseline.results.commit()
    print(f'{cat}: normal-only fit passed={passed}, clusters={counts}', flush=True)
    return result


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-fit', 900, hourly, lambda: fit(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    reserve_call(Path(directory) / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'],
                 seconds=3600, cap=payload['contract']['budget_usd'])
    baseline.results.commit()
    rows = {}
    for cat in payload['contract']['categories']:
        rows[cat] = worker.remote(cat, payload, directory, rates['cpu'])
    result = {'status': 'completed', 'passed': all(r['passed'] for r in rows.values()),
              'categories': rows, 'test_images_opened': 0, 'validation_images_opened': 0, 'gpu_calls': 0}
    baseline.write_json(Path(directory) / 'result.json', result)
    baseline.results.commit()
    return {'status': result['status'], 'passed': result['passed']}


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/native-normal-fit-v1.json').read_text())
    native = json.loads((baseline.REPO / 'reports/studies/modal/native-cnn-pilot/launch.json').read_text())
    paths = [Path(__file__), Path(__file__).with_name('modal_native_normal_models.py')]
    payload = {'contract': cfg, 'native_directory': native['remote_directory'],
               'native_info': {c: json.loads((baseline.REPO / f'reports/studies/modal/native-cnn-pilot/{c}-inference.json').read_text()) for c in cfg['categories']},
               'sources': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    payload['identity'] = fingerprint(payload)
    if cfg['prior_account_caps_usd'] + cfg['budget_usd'] > cfg['account_allocation_usd']:
        raise ValueError('account allocation exceeded')
    workspace = modal.Workspace.from_context()
    if float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('workspace main cap exceeded')
    live = workspace.billing.rates()
    cpu, mem = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 2 * rates['cpu'] * 930 / 3600 + rates['controller'] * 3630 / 3600
    if planned > cfg['budget_usd'] or (ROOT / 'fit-launch.json').exists():
        raise ValueError('budget exceeded or existing launch must be inspected')
    directory = '/results/native-normal-models/' + payload['identity'][:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'fit-launch.json', {'remote_directory': directory.removeprefix('/results'),
                         'call_id': call.object_id, 'payload': payload, 'rates': rates, 'planned_reservations_usd': planned})
    print(json.dumps({'call_id': call.object_id, 'cap_usd': cfg['budget_usd'], 'planned_usd': planned}))
