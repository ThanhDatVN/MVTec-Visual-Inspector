"""One parameter-free three-supplier maximum, scored from audited R20 caches."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_round2_common import reserve_call

app = modal.App('mvi-round3-max3', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/round3-max3'


def compute(cat, payload):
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

    cv2.setNumThreads(4)
    baseline.data.reload()
    for n, h in payload['sources'].items():
        if hash_file(Path('/workspace/scripts') / n) != h:
            raise ValueError('registered cache-composition source changed')
    base = Path('/results' + payload['reference_directory'])
    if hash_file(base / 'result.json') != payload['reference_sha256']:
        raise ValueError('R20 result changed')
    reference = payload['reference']['categories'][cat]
    folder = base / cat
    evaluation = json.loads((folder / 'evaluation.json').read_text())
    if evaluation['aupro_005'] != reference['aupro_005'] or evaluation['masks'] != reference['masks']:
        raise ValueError('category/reference metrics disagree')
    records = evaluation['records']
    normal = json.loads((folder / 'normal.json').read_text())
    calibration = json.loads((folder / 'mask-calibration.json').read_text())
    prepared = json.loads((base / 'prepare.json').read_text())['categories'][cat]
    dino_dir = Path(prepared['frozen_directory']) / 'tiled_knn'
    for n in ('validation.maps.npz', 'validation.predictions.json'):
        if hash_file(dino_dir / n) != prepared['dino_files']['tiled_knn/' + n]:
            raise ValueError('normal DINO supplier changed')
    root = Path('/data/baseline') / cat / 'data'
    dino = SplitPredictions.load(dino_dir, 'validation', root=root)
    cnn = SplitPredictions.load(folder / 'native', 'validation', root=root)
    sigma = payload['manifests'][cat]['reference']['tiled_knn']['spec']['evaluation']['smoothing_sigma']
    dm = {identity: quarter(m) / calibration['dino_p95'] for identity, m in zip(dino.ids, dino.native_maps(sigma))}
    nr = {r['id']: r for r in normal['records']}
    val_maps = []
    bank_info = json.loads((folder / 'cnn-normal.json').read_text())['banks']['native']
    for i, (identity, raw) in enumerate(zip(cnn.ids, cnn.native_maps(0.))):
        shard = folder / 'native/image-checkpoints/validation' / (fingerprint(identity)[:24] + '.npz')
        key = fingerprint({'bank_key': bank_info['key'], 'bank_sha': bank_info['bank_sha256'], 'id': identity})
        if not verified(shard, key):
            raise ValueError('normal CNN checkpoint changed')
        with np.load(shard, allow_pickle=False) as z:
            if not np.array_equal(z['map'].astype(np.float32), cnn.raw_maps[i]):
                raise ValueError('normal CNN bundle/checkpoint disagree')
        cm = quarter(cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 4.)) / calibration['cnn_p95']
        row = nr[identity]
        path = base / row['path']
        if hash_file(path) != row['sha256'] or not verified(path, row['key']):
            raise ValueError('normal PCA map changed')
        with np.load(path, allow_pickle=False) as z:
            pm = (z['layer0'] / normal['layer_p95'][0] + z['layer1'] / normal['layer_p95'][1]) / 2 / normal['aggregate_p95']
        val_maps.append(np.maximum(np.maximum(cm, dm[identity]), pm))
    name, gains, rule = mask_policy(load_config('/workspace/configs/recipes/candidate-v5-fusion.yaml'))
    if name != 'p95x1.3' or gains != (1.3,) or rule.as_dict() != calibration['rule']:
        raise ValueError('fixed mask policy changed')
    threshold = p95(replace(cnn, raw_maps=val_maps, input_sizes=list(cnn.native_sizes)), 0.) * 1.3
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    acc = accumulators(records)
    counts = {s: np.zeros(7, np.int64) for s in ('all', 'regular', 'shift')}
    for i, row in enumerate(records):
        path = base / row['path']
        if hash_file(path) != row['sha256'] or not verified(path, row['key']):
            raise ValueError('R20 public map changed')
        with np.load(path, allow_pickle=False) as z:
            candidate = np.maximum(z['control'], z['pca'])
        add_scores(acc, candidate, row, expected)
        size = tuple(row['native'])
        native = postprocess_map(candidate, input_size=size, native_size=size, sigma=0.)
        if row['mask']:
            with Image.open(row['mask']) as image:
                truth = np.asarray(image.convert('L')) > 0
        else:
            truth = np.zeros(native.shape, bool)
        binary = rule.apply(native, threshold)
        reject, label = bool(binary.any()), bool(row['label'])
        values = np.array([np.sum(binary & truth), np.sum(binary & ~truth), np.sum(~binary & truth),
                           reject and label, reject and not label, not reject and label, not reject and not label], np.int64)
        for subset in ('all', 'regular' if row['id'].endswith('_regular.png') else 'shift'):
            counts[subset] += values
        if i % 40 == 0:
            print(f'{cat}: cached three-way max {i + 1}/{len(records)}', flush=True)
    masks = {}
    for subset, values in counts.items():
        tp, fp, fn, itp, ifp, ifn, itn = map(int, values)
        masks[subset] = {'segf1': 2 * tp / max(1, 2 * tp + fp + fn), 'classf1': 2 * itp / max(1, 2 * itp + ifp + ifn),
                         'normal_image_fpr': ifp / max(1, ifp + itn), 'pixel_counts': [tp, fp, fn], 'image_counts': [itp, ifp, ifn, itn]}
    return {'aupro_005': {**reference['aupro_005'], 'max3': finish(acc)},
            'masks': {**reference['masks'], 'max3': masks}, 'normal_threshold': threshold,
            'control_metrics': 'Reused audited R20 metrics with unchanged source map/GT inventories and SHA checks',
            'new_feature_queries': 0, 'optimizer_steps': 0}


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts, min_containers=0, max_containers=4, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly):
    baseline.results.reload()
    action = cat + '-score'
    marker = Path(directory) / 'started' / (action + '.json')
    if marker.exists():
        raise ValueError('preserve started reservation; automatic retry blocked')
    baseline.write_json(marker, {'started_utc': time.time()})
    baseline.results.commit()
    started = time.perf_counter()
    try:
        row = compute(cat, payload)
        state, error = 'completed', None
    except Exception as exc:
        row, state, error = None, 'failed', str(exc)[:1000]
    baseline.write_json(Path(directory) / 'attempts' / (action + '-' + uuid.uuid4().hex[:8] + '.json'),
                        {'stage': action, 'status': state, 'seconds': time.perf_counter() - started, 'hourly_usd': hourly, 'error': error})
    if row:
        baseline.write_json(Path(directory) / cat / 'evaluation.json', row)
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return row


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    folder, cfg = Path(directory), payload['contract']
    reserve_call(folder / 'ledger.jsonl', account=1, action='controller', hourly=rates['controller'], seconds=7200, cap=.5)
    for cat in cfg['categories']:
        reserve_call(folder / 'ledger.jsonl', account=1, action=cat + '-score', hourly=rates['cpu'], seconds=600, cap=.5)
    status, calls = {'status': 'running', 'phase': 'max3_score'}, {}
    baseline.write_json(folder / 'status.json', status)
    baseline.results.commit()
    try:
        for cat in cfg['categories']:
            calls[cat] = worker.spawn(cat, payload, directory, rates['cpu']).object_id
        baseline.write_json(folder / 'calls.json', calls)
        baseline.results.commit()
        rows, errors = {}, []
        for cat, call_id in calls.items():
            try:
                rows[cat] = modal.FunctionCall.from_id(call_id).get()
            except Exception as exc:
                errors.append(cat + ': ' + str(exc)[:300])
        baseline.results.reload()
        if errors:
            raise RuntimeError('; '.join(errors))
        from modal_pca_native_fusion_report import decision

        pairs = {c: {'control': r['aupro_005']['bounded'], 'candidate': r['aupro_005']['max3']} for c, r in rows.items()}
        primary = decision({'replay_passed': True, 'categories': pairs}, cfg)
        baseline.write_json(folder / 'result.json', {'status': 'completed', 'categories': rows, 'primary_gate': primary,
                            'public_role': cfg['public_role'], 'production_promotion': False, 'new_feature_queries': 0})
        status.update(status='completed', phase='result')
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1500])
    baseline.write_json(folder / 'status.json', status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('use account1')
    prior = baseline.REPO / 'reports/studies/modal/round3-eight'
    old = json.loads((prior / 'launch.json').read_text())
    final = json.loads((prior / 'final-billing-and-apps.json').read_text())
    if final['root_call']['status'] != 'completed' or any(int(a['tasks']) for a in final['apps']) or not all(final['source_checks'].values()):
        raise ValueError('R20 must finish with a source/shutdown audit')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/round3-max3-v1.json').read_text())
    names = ['modal_round3_max3.py', 'modal_pca_native_fusion.py', 'modal_pca_native_fusion_report.py',
             'ad2_e21_fusion.py', 'server_export_submission.py']
    payload = {'contract': cfg, 'reference_directory': old['remote_directory'], 'reference': json.loads((prior / 'result.json').read_text()),
               'reference_sha256': hashlib.sha256((prior / 'result.json').read_bytes()).hexdigest(),
               'manifests': old['payload']['manifests'],
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if old['gross_before_usd'] + 14 + .5 + 1 > 25 or gross + .5 + 1 > 25 or (ROOT / 'launch.json').exists():
        raise ValueError('budget guard or duplicate launch')
    live = workspace.billing.rates()
    cpu, mem = float(live['cpu_hour_cost']), float(live['mem_gib_hour_cost'])
    rates = {'cpu': 4 * cpu + 16 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 8 * rates['cpu'] * 630 / 3600 + rates['controller'] * 7230 / 3600
    if planned > .5:
        raise ValueError('planned slots exceed cap')
    directory = '/results/round3-max3/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'gross_before_usd': gross})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': .5, 'planned_usd': planned}))
