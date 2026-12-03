"""Eight-category paired confirmation of the fixed native 7B composition."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import frozen_baseline_paths, reserve_call

app = modal.App('mvi-round3-eight', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/round3-eight'


def attempt(payload, directory, stage, seconds, hourly, function):
    from inspector.utils.hashing import hash_file

    baseline.results.reload()
    for name, digest in payload['sources'].items():
        if hash_file(Path('/workspace/scripts') / name) != digest:
            raise ValueError('registered eight-category source changed')
    action = stage + '-' + uuid.uuid4().hex[:12]
    # Parallel workers never append to a shared volume ledger. The controller
    # reserves every slot before any spawn. A committed start marker also makes
    # automatic preemption restarts fail closed instead of spending a second slot.
    ledger = [json.loads(s) for s in (Path(directory) / 'ledger.jsonl').read_text().splitlines()]
    slots = [r for r in ledger if r['action'] == stage and r['account'] == 1]
    if len(slots) != 1 or slots[0]['reserved_usd'] < hourly * (seconds + 30) / 3600 - 1e-12:
        raise ValueError('worker has no unique preregistered slot')
    marker = Path(directory) / 'started' / (stage + '.json')
    if marker.exists():
        raise ValueError('stage already started; preserve preempted reservation for explicit recovery')
    baseline.write_json(marker, {'stage': stage, 'action': action, 'payload': payload['identity'], 'started_utc': time.time()})
    baseline.results.commit()
    started = time.perf_counter()
    try:
        row = function()
        state, error = 'completed', None
    except Exception as exc:
        row, state, error = None, 'failed', f'{type(exc).__name__}: {str(exc)[:1200]}'
    baseline.write_json(Path(directory) / 'attempts' / (action + '.json'),
                        {'stage': stage, 'status': state, 'seconds': time.perf_counter() - started, 'hourly_usd': hourly, 'error': error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return row


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare(payload, directory, hourly):
    def run():
        from modal_pilot import cache

        from inspector.utils.hashing import hash_file

        baseline.data.reload()
        cache.reload()
        weight = Path(payload['prepared']['checkpoint'])
        if hash_file(weight) != payload['prepared']['sha256']:
            raise ValueError('pinned 7B checkpoint changed')
        wrn = Path('/cache/torch/hub/checkpoints') / payload['checkpoint']['filename']
        if hash_file(wrn) != payload['checkpoint']['sha256']:
            raise ValueError('pinned CNN checkpoint changed')
        rows = {}
        for cat in payload['contract']['categories']:
            base, manifest, _, frozen = frozen_baseline_paths(cat, payload['controls'][cat])
            if manifest != payload['manifests'][cat]:
                raise ValueError('local/remote data manifests differ')
            for row in manifest['entries']:
                if hash_file(base / 'data' / row['id']) != row['sha256']:
                    raise ValueError('dataset RGB changed')
                if row['mask'] and hash_file(base / 'data' / row['mask']) != row['mask_sha256']:
                    raise ValueError('dataset GT changed')
            scored = json.loads((frozen / 'scored.json').read_text())
            files = {n: h for n, h in scored['files'].items() if n.startswith('tiled_knn/')}
            if not files or any(hash_file(frozen / n) != h for n, h in files.items()):
                raise ValueError('frozen DINO supplier changed')
            rows[cat] = {'frozen_directory': str(frozen), 'dino_files': files,
                         'normal_ids': payload['normal_ids'][cat], 'verified_manifest': manifest['manifest_hash']}
        receipt = {'status': 'prepared', 'categories': rows, 'prepared': payload['prepared'],
                   'rgb_and_gt_checksums_only': True, 'new_public_features_opened': 0}
        baseline.write_json(Path(directory) / 'prepare.json', receipt)
        baseline.results.commit()
        return receipt
    return attempt(payload, directory, 'prepare', 600, hourly, run)


@app.function(gpu='A10', cpu=4, memory=32768, timeout=300, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=4, scaledown_window=2, retries=0)
def cnn(cat, split, payload, directory, hourly):
    from modal_pilot import cache
    from modal_round3_eight_native import run

    baseline.data.reload()
    cache.reload()
    if split == 'test_public' and not all(json.loads((Path(directory) / c / 'normal.json').read_text())['passed'] for c in payload['contract']['categories']):
        raise ValueError('all-category 7B normal gate required before public features')
    result = attempt(payload, directory, cat + '-cnn-' + split, 300, hourly, lambda: run(cat, payload, directory, split))
    if result['banks']['native']['normal_ids'] != payload['normal_ids'][cat]:
        raise ValueError('CNN/PCA training originals differ')
    baseline.write_json(Path(directory) / cat / ('cnn-normal.json' if split == 'validation' else 'cnn-inference.json'), result)
    baseline.results.commit()
    return {'passed': True}


@app.function(gpu='A100-80GB', cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=4, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    from modal_round3_eight_maps import compute

    return attempt(payload, directory, cat + '-7b-normal', 600, hourly, lambda: compute(cat, 'validation', payload, directory))


@app.function(gpu='A100-80GB', cpu=4, memory=65536, timeout=900, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=4, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    from modal_round3_eight_maps import compute

    return attempt(payload, directory, cat + '-7b-public', 900, hourly, lambda: compute(cat, 'test_public', payload, directory))


def evaluate(cat, payload, directory):
    from dataclasses import replace

    import cv2
    import numpy as np
    from ad2_e21_fusion import p95, quarter
    from modal_pca_native_fusion import accumulators, add_scores, finish
    from PIL import Image
    from server_export_submission import mask_policy

    from inspector.config import load_config
    from inspector.evaluate import SplitPredictions
    from inspector.models.base import postprocess_map
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    cv2.setNumThreads(4)
    folder = Path(directory) / cat
    root = Path(payload['data_root']) / cat / 'data'
    _, _, _, frozen = frozen_baseline_paths(cat, payload['controls'][cat])
    dino = {s: SplitPredictions.load(frozen / 'tiled_knn', s, root=root) for s in ('validation', 'test_public')}
    sigma = payload['manifests'][cat]['reference']['tiled_knn']['spec']['evaluation']['smoothing_sigma']
    dn = p95(dino['validation'], sigma)
    cnn_pred, cnn_maps, dino_maps = {}, {}, {}
    for split in ('validation', 'test_public'):
        pred = SplitPredictions.load(folder / 'native', split, root=root)
        cnn_maps[split] = [quarter(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4.)) for m in pred.native_maps(0.)]
        cnn_pred[split] = replace(pred, raw_maps=cnn_maps[split], input_sizes=list(pred.native_sizes))
        if set(pred.ids) != set(dino[split].ids):
            raise ValueError('CNN/DINO query identities differ')
        dino_maps[split] = {i: quarter(m) / dn for i, m in zip(dino[split].ids, dino[split].native_maps(sigma))}
    cn = p95(cnn_pred['validation'], 0.)
    if min(cn, dn) <= 0 or not np.isfinite([cn, dn]).all():
        raise ValueError('invalid matched control P95')
    norm = json.loads((folder / 'normal.json').read_text())
    normal_records = {r['id']: r for r in norm['records']}
    val_maps = {'control': [], 'bounded': []}
    for identity, cm in zip(cnn_pred['validation'].ids, cnn_maps['validation']):
        row = normal_records[identity]
        path = Path(directory) / row['path']
        if hash_file(path) != row['sha256'] or not verified(path, row['key']):
            raise ValueError('normal PCA map changed')
        with np.load(path, allow_pickle=False) as z:
            pm = (z['layer0'] / norm['layer_p95'][0] + z['layer1'] / norm['layer_p95'][1]) / 2 / norm['aggregate_p95']
        b = np.maximum(cm / cn, dino_maps['validation'][identity])
        val_maps['control'].append(b)
        val_maps['bounded'].append(b + .1 * np.minimum(np.maximum(pm - 1, 0), 3) * (b >= 1))
    mask_name, gains, mask_rule = mask_policy(load_config('/workspace/configs/recipes/candidate-v5-fusion.yaml'))
    if mask_name != 'p95x1.3' or gains != (1.3,):
        raise ValueError('registered fixed mask policy changed')
    thresholds = {n: p95(replace(cnn_pred['validation'], raw_maps=maps), 0.) * 1.3 for n, maps in val_maps.items()}
    baseline.write_json(folder / 'mask-calibration.json', {'thresholds': thresholds, 'rule': mask_rule.as_dict(),
                        'cnn_p95': cn, 'dino_p95': dn, 'source': 'normal validation only, fixed P95x1.3; no threshold search'})
    baseline.results.commit()
    pred = cnn_pred['test_public']
    records = [{'id': identity, 'native': list(size), 'label': int(label), 'mask': str(mask) if mask else None}
               for identity, size, label, mask in zip(pred.ids, pred.native_sizes, pred.labels, pred.mask_paths)]
    pca_records = {r['id']: r for r in json.loads((folder / 'inference.json').read_text())['records']}
    if set(pca_records) != set(pred.ids):
        raise ValueError('PCA/control query identities differ')
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    names = ('cnn', 'control', 'pca', 'replacement', 'bounded')
    acc = {n: accumulators(records) for n in names}
    counts = {n: {s: np.zeros(7, np.int64) for s in ('all', 'regular', 'shift')} for n in thresholds}
    saved = []
    for i, row in enumerate(records):
        new = pca_records[row['id']]
        path = Path(directory) / new['path']
        if new['native'] != row['native'] or new['label'] != row['label'] or hash_file(path) != new['sha256'] or not verified(path, new['key']):
            raise ValueError('PCA map identity/geometry changed')
        with np.load(path, allow_pickle=False) as z:
            pm = z['pca'].copy()
        cm = cnn_maps['test_public'][i] / cn
        b = np.maximum(cm, dino_maps['test_public'][row['id']])
        maps = {'cnn': cm, 'control': b, 'pca': pm, 'replacement': np.maximum(cm, pm),
                'bounded': b + .1 * np.minimum(np.maximum(pm - 1, 0), 3) * (b >= 1)}
        if any(m.shape != b.shape or not np.isfinite(m).all() for m in maps.values()):
            raise ValueError('invalid fixed composition map')
        for name, m in maps.items():
            add_scores(acc[name], m, row, expected)
        size = tuple(row['native'])
        if row['mask']:
            with Image.open(row['mask']) as image:
                truth = np.asarray(image.convert('L')) > 0
        else:
            truth = np.zeros((size[1], size[0]), bool)
        for name, threshold in thresholds.items():
            native = postprocess_map(maps[name], input_size=size, native_size=size, sigma=0.)
            binary = mask_rule.apply(native, threshold)
            reject, label = bool(binary.any()), bool(row['label'])
            values = np.array([np.sum(binary & truth), np.sum(binary & ~truth), np.sum(~binary & truth),
                               reject and label, reject and not label, not reject and label, not reject and not label], np.int64)
            for subset in ('all', 'regular' if row['id'].endswith('_regular.png') else 'shift'):
                counts[name][subset] += values
        target = folder / 'maps' / (fingerprint(row['id'])[:24] + '.npz')
        key = fingerprint({'payload': payload['identity'], 'id': row['id']})
        save_npz(target, maps, key)
        saved.append({**row, 'path': target.relative_to(Path(directory)).as_posix(), 'key': key, 'sha256': hash_file(target)})
        if i % 40 == 0:
            print(f'{cat}: eight-category paired metrics {i + 1}/{len(records)}', flush=True)
    metrics = {n: finish(a) for n, a in acc.items()}
    masks = {}
    for name, subsets in counts.items():
        masks[name] = {}
        for subset, values in subsets.items():
            tp, fp, fn, itp, ifp, ifn, itn = map(int, values)
            masks[name][subset] = {'segf1': 2 * tp / max(1, 2 * tp + fp + fn), 'classf1': 2 * itp / max(1, 2 * itp + ifp + ifn),
                                   'normal_image_fpr': ifp / max(1, ifp + itn), 'pixel_counts': [tp, fp, fn], 'image_counts': [itp, ifp, ifn, itn]}
    replay = None
    if cat in payload['two_category_reference']['categories']:
        reference = payload['two_category_reference']['categories'][cat]
        errors = {n: {s: abs(metrics[n][s] - reference[n][s]) for s in ('all', 'regular', 'shift')} for n in ('cnn', 'control')}
        replay = {'errors': errors, 'passed': max(e for v in errors.values() for e in v.values()) <= 1e-10}
    result = {'aupro_005': metrics, 'masks': masks, 'control_replay': replay, 'records': saved, 'production_promotion': False}
    baseline.write_json(folder / 'evaluation.json', result)
    baseline.results.commit()
    return {'aupro_005': metrics, 'masks': masks, 'control_replay': replay}


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts, min_containers=0, max_containers=4, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-score', 600, hourly, lambda: evaluate(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=24000, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    folder, cfg = Path(directory), payload['contract']
    reserve_call(folder / 'ledger.jsonl', account=1, action='controller', hourly=rates['controller'], seconds=24000, cap=cfg['budget_usd'])
    reserve_call(folder / 'ledger.jsonl', account=1, action='prepare', hourly=rates['cpu'], seconds=600, cap=cfg['budget_usd'])
    for cat in cfg['categories']:
        for stage, seconds, hourly in ((cat + '-cnn-validation', 300, rates['cnn']), (cat + '-cnn-test_public', 300, rates['cnn']),
                                        (cat + '-7b-normal', 600, rates['gpu']), (cat + '-7b-public', 900, rates['gpu']),
                                        (cat + '-score', 600, rates['cpu'])):
            reserve_call(folder / 'ledger.jsonl', account=1, action=stage, hourly=hourly, seconds=seconds, cap=cfg['budget_usd'])
    status, calls = {'status': 'running', 'phase': 'prepare'}, {}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.write_json(folder / 'calls.json', calls)
        baseline.results.commit()

    def batch(function, stage, arguments):
        status['phase'] = stage
        invocations = []
        for cat, args in arguments:
            invocation = function.spawn(*args)
            calls[cat + '-' + stage] = invocation.object_id
            invocations.append((cat, invocation))
        persist()
        output = {}
        errors = []
        for cat, invocation in invocations:
            try:
                output[cat] = invocation.get()
            except Exception as exc:
                errors.append(cat + ': ' + str(exc)[:400])
        baseline.results.reload()
        if errors:
            raise RuntimeError('; '.join(errors))
        return output

    try:
        persist()
        prepare.remote(payload, directory, rates['cpu'])
        baseline.results.reload()
        batch(cnn, 'cnn-normal', [(c, (c, 'validation', payload, directory, rates['cnn'])) for c in cfg['categories']])
        normals = batch(normal, '7b-normal', [(c, (c, payload, directory, rates['gpu'])) for c in cfg['categories']])
        if not all(r['passed'] for r in normals.values()):
            status.update(status='completed', phase='stopped_normal_gate')
            persist()
            return status
        batch(cnn, 'cnn-public', [(c, (c, 'test_public', payload, directory, rates['cnn'])) for c in cfg['categories']])
        batch(public, '7b-public', [(c, (c, payload, directory, rates['gpu'])) for c in cfg['categories']])
        rows = batch(score, 'score', [(c, (c, payload, directory, rates['cpu'])) for c in cfg['categories']])
        from modal_pca_native_fusion_report import decision

        gate_rows = {c: {'control': r['aupro_005']['control'], 'candidate': r['aupro_005']['bounded']} for c, r in rows.items()}
        replay_passed = all(r['control_replay']['passed'] for r in rows.values() if r['control_replay'] is not None)
        primary = decision({'replay_passed': replay_passed, 'categories': gate_rows}, cfg)
        result = {'status': 'completed', 'categories': rows, 'primary_gate': primary,
                  'control_replay_passed': replay_passed, 'public_role': cfg['public_role'],
                  'historical_rice_gate': 'FAIL, unchanged; not a v6 reproduction', 'top100_established': False, 'production_promotion': False}
        baseline.write_json(folder / 'result.json', result)
        status.update(status='completed', phase='eight_category_result')
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1800])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('use account1')
    prior = baseline.REPO / 'reports/studies/modal'
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/round3-eight-v1.json').read_text())
    prep = json.loads((prior / 'round3-eight-preflight/prepare.json').read_text())
    if not json.loads((prior / 'round3-eight-preflight/profile.json').read_text())['passed']:
        raise ValueError('eight-category normal preflight failed')
    native = json.loads((prior / 'native-cnn-pilot/launch.json').read_text())
    controls = json.loads((prior / 'full-mask-screen/launch.json').read_text())['payload']['controls']
    names = ['modal_round3_eight.py', 'modal_round3_eight_native.py', 'modal_round3_eight_maps.py',
             'modal_dinov3_7b_maps.py', 'modal_streaming_moments.py', 'modal_pca_native_fusion.py', 'modal_pca_native_fusion_report.py', 'modal_round2_common.py']
    payload = {'contract': cfg, 'checkpoint': native['payload']['checkpoint'], 'prepared': prep['prepared'],
               'data_root': '/data/baseline', 'controls': controls,
               'normal_ids': {c: prep['categories'][c]['normal_ids'] for c in cfg['categories']},
               'manifests': {c: json.loads((baseline.REPO / 'artifacts/modal/baseline' / (c + '.json')).read_text()) for c in cfg['categories']},
               'two_category_reference': json.loads((prior / 'dinov3-7b-map-pilot/query-result.json').read_text()),
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    payload['model_source_sha256'] = payload['sources']['modal_round3_eight_native.py']
    payload['identity'] = fingerprint(payload)
    directory = '/results/round3-eight/' + payload['identity'][:20]
    payload['native_directory'] = directory.removeprefix('/results')
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if gross + cfg['budget_usd'] + 1 > 25 or (ROOT / 'launch.json').exists():
        raise ValueError('account main cap exceeded or existing launch')
    live = workspace.billing.rates()
    cpu, mem, a10, a100 = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g', 'gpu_hour_cost_a100_80gb'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'cnn': a10 + 4 * cpu + 32 * mem,
             'gpu': a100 + 4 * cpu + 64 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 8 * rates['cnn'] * 660 / 3600 + 8 * rates['gpu'] * 1560 / 3600 + rates['cpu'] * (9 * 630) / 3600 + rates['controller'] * 24030 / 3600
    if planned > cfg['budget_usd']:
        raise ValueError('timeout slots exceed budget')
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'gross_before_usd': gross, 'unmetered_reserve_usd': 1})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': cfg['budget_usd'], 'planned_usd': planned}))
