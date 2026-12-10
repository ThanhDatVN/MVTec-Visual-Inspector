"""CPU-only, replay-gated composition of the frozen R3 and R5 map suppliers."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import suppress
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import reserve_call, retry_failed_controller
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-pca-native-fusion', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/pca-native-fusion'
LAUNCH = ROOT / 'launch.json'


def accumulators(records):
    from inspector.metrics.aupro import PROAccumulator

    rate = min(1., 2000000 / sum(r['native'][0] * r['native'][1] for r in records))
    return {s: PROAccumulator(negative_rate=rate, seed=0) for s in ('all', 'regular', 'shift')}


def add_scores(acc, quarter_map, row, expected):
    import numpy as np
    from PIL import Image

    from inspector.models.base import postprocess_map
    from inspector.utils.hashing import hash_file

    size = tuple(row['native'])
    native = postprocess_map(quarter_map, input_size=size, native_size=size, sigma=0.)
    if row['mask']:
        if hash_file(Path(row['mask'])) != expected[row['id']]['mask_sha256']:
            raise ValueError('ground truth differs from original manifest')
        with Image.open(row['mask']) as image:
            truth = np.asarray(image.convert('L')) > 0
    else:
        truth = np.zeros((size[1], size[0]), bool)
    if native.shape != truth.shape or not np.isfinite(native).all():
        raise ValueError('invalid native candidate/control map')
    for subset in ('all', 'regular' if row['id'].endswith('_regular.png') else 'shift'):
        acc[subset].add(native, truth)


def finish(acc):
    return {s: a.curves((.05,), num_thresholds=512)[.05].au_pro for s, a in acc.items()}


def replay(payload, directory):
    import cv2
    import numpy as np
    from ad2_e21_fusion import p95, quarter

    from inspector.evaluate import SplitPredictions
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    cv2.setNumThreads(4)
    original, cfg = payload['native']['payload'], payload['contract']
    if hash_file(Path('/workspace/scripts/modal_native_cnn_training.py')) != original['model_source_sha256']:
        raise ValueError('R3 feature source changed')
    rows = {}
    for cat in cfg['categories']:
        root = Path('/data/native-cnn') / cat / 'data'
        source = Path('/results' + payload['native']['remote_directory']) / cat
        native_info = payload['native_inference'][cat]['banks']['native']
        if hash_file(source / 'native/bank.npz') != native_info['bank_sha256']:
            raise ValueError('R3 CNN bank changed')
        for name, digest in original['imports'][cat]['files'].items():
            if hash_file(Path('/data/native-cnn-import') / name) != digest:
                raise ValueError('frozen R3 DINO import changed')
        dino_root = Path('/data/native-cnn-import') / cat / 'dino'
        dino = {s: SplitPredictions.load(dino_root, s, root=root) for s in ('validation', 'test_public')}
        sigma = original['manifests'][cat]['reference']['tiled_knn']['spec']['evaluation']['smoothing_sigma']
        dn = p95(dino['validation'], sigma)
        cnn_raw = {s: SplitPredictions.load(source / 'native', s, root=root) for s in ('validation', 'test_public')}
        from dataclasses import replace

        cnn = {}
        for split, prediction in cnn_raw.items():
            for i, identity in enumerate(prediction.ids):
                shard = source / 'native/image-checkpoints' / split / f'{fingerprint(identity)[:24]}.npz'
                key = fingerprint({'bank_key': native_info['key'], 'bank_sha': native_info['bank_sha256'], 'id': identity})
                if not verified(shard, key):
                    raise ValueError('R3 image checkpoint is incomplete')
                with np.load(shard, allow_pickle=False) as z:
                    if not np.array_equal(z['map'].astype(np.float32), prediction.raw_maps[i]):
                        raise ValueError('R3 prediction bundle differs from verified checkpoint')
            maps = [quarter(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4.)) for m in prediction.native_maps(0.)]
            cnn[split] = replace(prediction, raw_maps=maps, input_sizes=list(prediction.native_sizes))
        cn = p95(cnn['validation'], 0.)
        frozen = payload['native_result']['categories'][cat]['rows']['native']['calibration']
        tol = cfg['replay_gate']['normal_p95_relative_tolerance']
        if abs(cn / frozen['cnn_p95'] - 1) > tol or abs(dn / frozen['dino_p95'] - 1) > tol:
            raise ValueError('R3 normal scales failed replay')
        test = cnn['test_public']
        dm = {identity: quarter(m) / dn for identity, m in zip(dino['test_public'].ids, dino['test_public'].native_maps(sigma))}
        if set(test.ids) != set(dm):
            raise ValueError('R3 CNN/DINO image identities differ')
        records = []
        for i, identity in enumerate(test.ids):
            path = Path(directory) / cat / 'control' / f'{i:04d}.npz'
            qcnn = test.raw_maps[i] / cn
            key = fingerprint({'payload': payload['identity'], 'cat': cat, 'id': identity, 'kind': 'control'})
            save_npz(path, {'cnn': qcnn, 'control': np.maximum(qcnn, dm[identity])}, key)
            records.append({'id': identity, 'label': int(test.labels[i]), 'native': list(test.native_sizes[i]),
                            'mask': test.mask_paths[i], 'path': path.relative_to(Path(directory)).as_posix(), 'key': key, 'sha256': hash_file(path)})
        baseline.results.commit()
        expected = {r['id']: r for r in original['manifests'][cat]['entries'] if r['split'] == 'test_public'}
        acc = accumulators(records)
        for row in records:
            with np.load(Path(directory) / row['path'], allow_pickle=False) as z:
                add_scores(acc, z['control'], row, expected)
        metrics = finish(acc)
        old = payload['native_result']['categories'][cat]['rows']['native']['metrics']['aupro_005']
        delta = abs(metrics['all'] - old)
        rows[cat] = {'records': records, 'aupro_005': metrics, 'original_r3_aupro': old,
                     'replay_absolute_error': delta, 'passed': delta <= cfg['replay_gate']['all_category_aupro_absolute_tolerance'],
                     'normal_scales': {'cnn': cn, 'dino': dn}, 'pca_maps_opened': 0}
        print(f'{cat}: R3 replay {metrics["all"]:.8f}, original {old:.8f}', flush=True)
    row = {'status': 'replayed', 'passed': all(r['passed'] for r in rows.values()), 'categories': rows, 'candidate_maps_opened': 0}
    baseline.write_json(Path(directory) / 'replay.json', row)
    baseline.results.commit()
    return row


def fusion(payload, directory):
    import cv2
    import numpy as np
    from ad2_e21_fusion import quarter

    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    replayed = json.loads((Path(directory) / 'replay.json').read_text())
    if not replayed['passed']:
        raise ValueError('candidate access forbidden after control replay failure')
    output = {}
    for cat in payload['contract']['categories']:
        source = Path('/results' + payload['pca']['remote_directory']) / cat
        receipt = source / 'inference.json'
        if hash_file(receipt) != payload['pca_inference_sha256'][cat]:
            raise ValueError('fitted R5 source receipt changed')
        pca = {r['id']: r for r in json.loads(receipt.read_text())['records']}
        control = replayed['categories'][cat]
        if set(pca) != {r['id'] for r in control['records']}:
            raise ValueError('PCA and CNN public identities differ')
        expected = {r['id']: r for r in payload['native']['payload']['manifests'][cat]['entries'] if r['split'] == 'test_public'}
        acc = accumulators(control['records'])
        records = []
        for i, row in enumerate(control['records']):
            old_path = Path(directory) / row['path']
            r = pca[row['id']]
            path = source / r['path']
            if r['label'] != row['label'] or hash_file(path) != r['sha256'] or not verified(path, r['key']) or hash_file(old_path) != row['sha256']:
                raise ValueError('frozen composition input changed')
            with np.load(path, allow_pickle=False) as z:
                q = quarter(z['pca'])
            with np.load(old_path, allow_pickle=False) as z:
                if q.shape != z['cnn'].shape:
                    raise ValueError('quarter-native geometry differs')
                candidate = np.maximum(z['cnn'], q)
            target = Path(directory) / cat / 'candidate' / f'{i:04d}.npz'
            key = fingerprint({'source': r['sha256'], 'cnn': row['sha256'], 'policy': payload['identity']})
            save_npz(target, {'map': candidate}, key)
            # Score the saved float32 artifact, not an alternate in-memory path.
            with np.load(target, allow_pickle=False) as z:
                add_scores(acc, z['map'], row, expected)
            records.append({'id': row['id'], 'path': target.relative_to(Path(directory)).as_posix(), 'sha256': hash_file(target), 'key': key})
            if i % 16 == 15:
                baseline.results.commit()
            if i % 40 == 0:
                print(f'{cat}: fixed PCA+CNN fusion {i + 1}/{len(control["records"])}', flush=True)
        output[cat] = {'control': control['aupro_005'], 'candidate': finish(acc), 'records': records,
                       'historical_lr2_context': payload['lr2_context'][cat], 'masks_generated': 0}
        baseline.results.commit()
    result = {'status': 'completed', 'categories': output, 'replay_passed': True, 'production_promotion': False}
    baseline.write_json(Path(directory) / 'result.json', result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(stage, payload, directory, rates):
    return attempt({'contract': payload['contract']}, directory, stage, 900, rates['cpu'],
                   lambda: replay(payload, directory) if stage == 'replay' else fusion(payload, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates, resume=False):
    baseline.results.reload()
    folder = Path(directory)
    previous = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else None
    if previous and previous['status'] == 'completed':
        return previous
    calls_path = folder / 'calls.json'
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else {}
    if retry_failed_controller(resume, previous):
        baseline.write_json(folder / ('prior-calls-' + uuid.uuid4().hex[:8] + '.json'), calls)
        calls = {}
    status = {'status': 'running', 'phase': 'replay', 'promotion': False}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()
    try:
        reserve_call(folder / 'ledger.jsonl', account=3, action='controller-' + uuid.uuid4().hex[:10], hourly=rates['controller'], seconds=7200, cap=payload['contract']['budget_usd'])
        persist()
        for stage in ('replay', 'fusion'):
            name = 'replay.json' if stage == 'replay' else 'result.json'
            if not (folder / name).exists():
                status['phase'] = stage
                persist()
                if stage not in calls:
                    call = worker.spawn(stage, payload, directory, rates)
                    calls[stage] = call.object_id
                    baseline.write_json(calls_path, calls)
                    baseline.results.commit()
                modal.FunctionCall.from_id(calls[stage]).get()
                baseline.results.reload()
            if stage == 'replay' and not json.loads((folder / name).read_text())['passed']:
                status.update(status='completed', phase='stopped_replay_gate')
                persist()
                return status
        status.update(status='completed', phase='fixed_fusion_development_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(resume: bool = False, execution_revision: str = ''):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/pca-native-fusion-v1.json').read_text())
    native = json.loads((baseline.REPO / 'reports/studies/modal/native-cnn-pilot/launch.json').read_text())
    pca = json.loads((baseline.REPO / 'reports/studies/modal/subspace-map-pilot/launch.json').read_text())
    payload = {'contract': cfg, 'native': native, 'pca': {'remote_directory': pca['remote_directory']},
               'native_inference': {}, 'pca_inference_sha256': {},
               'native_result': json.loads((baseline.REPO / 'reports/studies/modal/native-cnn-pilot/result.json').read_text()),
               'lr2_context': json.loads((baseline.REPO / 'reports/studies/fusion-head/hybrid_check.json').read_text())['categories']}
    for cat in cfg['categories']:
        payload['native_inference'][cat] = json.loads((baseline.REPO / f'reports/studies/modal/native-cnn-pilot/{cat}-inference.json').read_text())
        payload['pca_inference_sha256'][cat] = hashlib.sha256((baseline.REPO / f'reports/studies/modal/subspace-map-pilot/{cat}/inference.json').read_bytes()).hexdigest()
    payload['worker_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    payload['identity'] = fingerprint(payload)
    if cfg['prior_account_caps_usd'] + cfg['budget_usd'] > cfg['account_allocation_usd']:
        raise ValueError('account allocation exceeded')
    workspace = modal.Workspace.from_context()
    if float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('workspace main cap exceeded')
    live = workspace.billing.rates()
    cpu, mem = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 2 * rates['cpu'] * 930 / 3600 + rates['controller'] * 7230 / 3600
    if planned > cfg['budget_usd']:
        raise ValueError('planned calls exceed cap')
    directory = '/results/pca-native-fusion/' + payload['identity'][:20]
    if resume:
        old = json.loads(LAUNCH.read_text())
        if old['payload'] != payload:
            fix = json.loads((baseline.REPO / 'configs/experiments/modal/pca-native-fusion-execution-fix-v1.json').read_text())
            def causal(p):
                return {k: v for k, v in p.items() if k not in ('worker_sha256', 'identity')}
            if execution_revision != fix['revision'] or causal(payload) != causal(old['payload']) or old['payload']['worker_sha256'] != fix['old_worker_sha256'] or payload['worker_sha256'] != fix['new_worker_sha256']:
                raise ValueError('worker/payload changed outside the registered import-only execution revision')
            baseline.write_json(ROOT / 'execution-revision.json', fix)
            payload = old['payload']
        baseline.write_json(ROOT / 'launch-history' / (old['call_id'] + '.json'), old)
        directory = '/results' + old['remote_directory']
    call = pipeline.spawn(payload, directory, rates, resume=resume)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'call_id': call.object_id,
                               'payload': payload, 'rates': rates, 'planned_reservations_usd': planned,
                               'execution_worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               'execution_revision': execution_revision})
    print(json.dumps({'call_id': call.object_id, 'cap_usd': cfg['budget_usd'], 'planned_reservations_usd': planned}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    remote = launch['remote_directory']
    paths = ['status.json', 'replay.json', 'result.json', 'calls.json', 'ledger.jsonl']
    with suppress(FileNotFoundError, modal.exception.NotFoundError):
        paths += ['attempts/' + Path(e.path).name for e in baseline.results.listdir(remote + '/attempts')]
    for name in paths:
        try:
            raw = b''.join(baseline.results.read_file(remote + '/' + name))
        except FileNotFoundError:
            continue
        target = baseline.REPO / 'artifacts/modal/pca-native-fusion/ledger.jsonl' if name.endswith('.jsonl') else ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print((ROOT / 'status.json').read_text())
