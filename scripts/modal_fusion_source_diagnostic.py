"""CPU-only, hash-checked analysis of the frozen R6 source contributions."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-fusion-source-diagnostic', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/fusion-source-diagnostic'


def run(payload, directory):
    import cv2
    import numpy as np
    from modal_fusion_contributions import contribution_counts
    from modal_pca_native_fusion import accumulators, finish
    from PIL import Image

    from inspector.models.base import postprocess_map
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    baseline.data.reload()
    for name, digest in payload['source_sha256'].items():
        if hash_file(Path('/workspace/scripts') / name) != digest:
            raise ValueError('diagnostic source changed')
    source = Path('/results' + payload['source_directory'])
    saved = {}
    for name, digest in payload['receipts'].items():
        path = source / name
        if hash_file(path) != digest:
            raise ValueError('R6 source receipt changed')
        saved[name] = json.loads(path.read_text())
    replay, fusion = saved['replay.json'], saved['result.json']
    if not replay['passed'] or fusion['status'] != 'completed':
        raise ValueError('R6 source run not completed and replayed')
    categories = {}
    cfg = payload['contract']
    for cat in cfg['categories']:
        rows = replay['categories'][cat]['records']
        candidates = {r['id']: r for r in fusion['categories'][cat]['records']}
        if set(candidates) != {r['id'] for r in rows}:
            raise ValueError('paired identities differ')
        expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
        accum = {k: accumulators(rows) for k in ('cnn', 'control', 'candidate')}
        groups = {}
        per_image = []
        for i, row in enumerate(rows):
            pair = candidates[row['id']]
            paths = [source / r['path'] for r in (row, pair)]
            for p, r in zip(paths, (row, pair)):
                if hash_file(p) != r['sha256'] or not verified(p, r['key']):
                    raise ValueError('frozen source blob changed')
            with np.load(paths[0], allow_pickle=False) as z:
                quarter = {'cnn': z['cnn'].copy(), 'control': z['control'].copy()}
            with np.load(paths[1], allow_pickle=False) as z:
                quarter['candidate'] = z['map'].copy()
            size = tuple(row['native'])
            native = {k: postprocess_map(q, input_size=size, native_size=size, sigma=0.) for k, q in quarter.items()}
            if row['mask']:
                if hash_file(Path(row['mask'])) != expected[row['id']]['mask_sha256']:
                    raise ValueError('ground truth changed')
                with Image.open(row['mask']) as im:
                    truth = np.asarray(im.convert('L')) > 0
            else:
                truth = np.zeros((size[1], size[0]), bool)
            subset = 'regular' if row['id'].endswith('_regular.png') else 'shift'
            counts = contribution_counts(**native, truth=truth, threshold=cfg['diagnostic_threshold'])
            for group in ('all', subset, 'anomalous' if row['label'] else 'normal'):
                dest = groups.setdefault(group, dict.fromkeys(counts, 0))
                for k, v in counts.items():
                    dest[k] += v
            per_image.append({'id': row['id'], 'label': row['label'], **counts})
            for name, score in native.items():
                for group in ('all', subset):
                    accum[name][group].add(score, truth)
            if i % 40 == 0:
                print(f'{cat}: contribution diagnostic {i + 1}/{len(rows)}', flush=True)
        metrics = {k: finish(a) for k, a in accum.items()}
        errors = {k: {s: abs(metrics[k][s] - fusion['categories'][cat][k][s]) for s in metrics[k]}
                  for k in ('control', 'candidate')}
        if any(e > cfg['replay_tolerance'] for row_errors in errors.values() for e in row_errors.values()):
            raise ValueError('diagnostic evaluator differs from frozen R6')
        categories[cat] = {'aupro_005': metrics, 'replay_absolute_errors': errors, 'counts': groups,
                           'per_image': per_image, 'images': len(rows)}
        baseline.write_json(Path(directory) / f'{cat}.json', categories[cat])
        baseline.results.commit()
    result = {'status': 'completed', 'categories': categories, 'gpu_calls': 0, 'masks_generated': 0,
              'production_promotion': False, 'threshold_selection': False}
    baseline.write_json(Path(directory) / 'result.json', result)
    baseline.results.commit()
    return {'status': 'completed', 'categories': list(categories)}


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(payload, directory, hourly):
    return attempt(payload, directory, 'contribution-diagnostic', 900, hourly, lambda: run(payload, directory))


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/fusion-contributions-v1.json').read_text())
    old = baseline.REPO / 'reports/studies/modal/pca-native-fusion'
    launch = json.loads((old / 'launch.json').read_text())
    sources = [Path(__file__), Path(__file__).with_name('modal_fusion_contributions.py'),
               Path(__file__).with_name('modal_pca_native_fusion.py')]
    payload = {'contract': cfg, 'source_directory': launch['remote_directory'],
               'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
               'receipts': {n: hashlib.sha256((old / n).read_bytes()).hexdigest() for n in ('replay.json', 'result.json')},
               'manifests': launch['payload']['native']['payload']['manifests']}
    payload['identity'] = fingerprint(payload)
    if cfg['prior_account_caps_usd'] + cfg['budget_usd'] > cfg['account_allocation_usd']:
        raise ValueError('account allocation exceeded')
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if gross + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('workspace main cap exceeded')
    live = workspace.billing.rates()
    hourly = 4 * float(live['cpu_hour_cost']) + 16 * float(live['mem_gib_hour_cost'])
    planned = hourly * 930 / 3600
    if planned > cfg['budget_usd']:
        raise ValueError('worker reservation exceeds cap')
    if (ROOT / 'launch.json').exists():
        raise ValueError('diagnostic already launched; inspect existing receipt')
    directory = '/results/fusion-source-diagnostic/' + payload['identity'][:20]
    call = worker.spawn(payload, directory, hourly)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'),
                        'call_id': call.object_id, 'payload': payload, 'hourly_usd': hourly,
                        'planned_reservations_usd': planned, 'gross_before_usd': gross})
    print(json.dumps({'call_id': call.object_id, 'cap_usd': cfg['budget_usd'], 'planned_usd': planned}))


if __name__ == '__main__':
    launch = json.loads((ROOT / 'launch.json').read_text())
    remote = launch['remote_directory']
    names = ['result.json', *[c + '.json' for c in launch['payload']['contract']['categories']]]
    for entry in baseline.results.listdir(remote + '/attempts'):
        names.append('attempts/' + Path(entry.path).name)
    for name in names:
        try:
            raw = b''.join(baseline.results.read_file(remote + '/' + name))
        except FileNotFoundError:
            continue
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print(json.dumps({'result_collected': (ROOT / 'result.json').exists()}))
