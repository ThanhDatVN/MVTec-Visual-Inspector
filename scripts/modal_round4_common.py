"""Bounded account1 research on immutable R20 suppliers; no production changes."""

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

CAPS = {'round4-cls': 5., 'round4-component-mass': .8}


def make_payload(study, names):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('use modal_env account1')
    root = baseline.REPO / 'reports/studies/modal/round3-eight'
    old = json.loads((root / 'launch.json').read_text())
    final = json.loads((root / 'final-billing-and-apps.json').read_text())
    if final['root_call']['status'] != 'completed' or not all(final['source_checks'].values()) or any(int(a['tasks']) for a in final['apps']):
        raise ValueError('audited completed R20 required')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal' / (study + '-v1.json')).read_text())
    if cfg['budget_usd'] != CAPS[study]:
        raise ValueError('unregistered cap')
    payload = {'contract': cfg, 'reference_directory': old['remote_directory'],
               'reference_sha256': hashlib.sha256((root / 'result.json').read_bytes()).hexdigest(),
               'reference': json.loads((root / 'result.json').read_text()),
               'prepared': old['payload']['prepared'], 'data_root': '/data/baseline',
               'normal_ids': {c: old['payload']['normal_ids'][c] for c in cfg['categories']},
               'manifests': {c: old['payload']['manifests'][c] for c in cfg['categories']},
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if gross + sum(CAPS.values()) + 1 > 25:
        raise ValueError('account main guard: new caps plus unmetered reserve')
    live = workspace.billing.rates()
    cpu, mem = float(live['cpu_hour_cost']), float(live['mem_gib_hour_cost'])
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': float(live['gpu_hour_cost_h100']) + 4 * cpu + 64 * mem,
             'controller': .125 * cpu + .5 * mem}
    audit = {'gross_before_usd': gross, 'round4_caps': CAPS, 'unmetered_reserve_usd': 1,
             'main_cap_usd': 25, 'credit_budget_usd': 30, 'historical_rice_gate': 'FAIL unchanged'}
    return payload, rates, audit


def source_gate(payload):
    from inspector.utils.hashing import hash_file

    for name, digest in payload['sources'].items():
        if hash_file(Path('/workspace/scripts') / name) != digest:
            raise ValueError('registered source changed: ' + name)


def reserve_slots(payload, directory, slots):
    baseline.results.reload()
    path = Path(directory) / 'ledger.jsonl'
    if path.exists():
        raise ValueError('existing ledger; inspect before explicit recovery')
    for stage, seconds, hourly in slots:
        reserve_call(path, account=1, action=stage, hourly=hourly, seconds=seconds, cap=payload['contract']['budget_usd'])
    baseline.results.commit()


def attempt(payload, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    source_gate(payload)
    rows = [json.loads(s) for s in (Path(directory) / 'ledger.jsonl').read_text().splitlines()]
    matches = [r for r in rows if r['action'] == stage and r['account'] == 1]
    if len(matches) != 1 or matches[0]['reserved_usd'] < hourly * (seconds + 30) / 3600 - 1e-12:
        raise ValueError('worker lacks unique budget slot')
    marker = Path(directory) / 'started' / (stage + '.json')
    if marker.exists():
        raise ValueError('started slot cannot be retried automatically')
    action = stage + '-' + uuid.uuid4().hex[:10]
    baseline.write_json(marker, {'stage': stage, 'action': action, 'started_utc': time.time()})
    baseline.results.commit()
    started = time.perf_counter()
    try:
        result = function()
        state, error = 'completed', None
    except Exception as exc:
        result, state, error = None, 'failed', f'{type(exc).__name__}: {str(exc)[:1000]}'
    baseline.write_json(Path(directory) / 'attempts' / (action + '.json'),
                        {'stage': stage, 'status': state, 'seconds': time.perf_counter() - started, 'hourly_usd': hourly, 'error': error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return result


def normal_suppliers(cat, payload):
    """Reconstruct exactly the fixed R20 normal B/F7 quarter maps and metadata."""
    import cv2
    import numpy as np
    from ad2_e21_fusion import quarter

    from inspector.evaluate import SplitPredictions
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    base = Path('/results' + payload['reference_directory'])
    if hash_file(base / 'result.json') != payload['reference_sha256']:
        raise ValueError('frozen R20 result changed')
    folder = base / cat
    preparation = json.loads((base / 'prepare.json').read_text())['categories'][cat]
    dino_dir = Path(preparation['frozen_directory']) / 'tiled_knn'
    for n in ('validation.maps.npz', 'validation.predictions.json'):
        if hash_file(dino_dir / n) != preparation['dino_files']['tiled_knn/' + n]:
            raise ValueError('normal DINO source changed')
    root = Path(payload['data_root']) / cat / 'data'
    cnn = SplitPredictions.load(folder / 'native', 'validation', root=root)
    dino = SplitPredictions.load(dino_dir, 'validation', root=root)
    cal = json.loads((folder / 'mask-calibration.json').read_text())
    normal = json.loads((folder / 'normal.json').read_text())
    records = {r['id']: r for r in normal['records']}
    if set(cnn.ids) != set(dino.ids) or set(cnn.ids) != set(records):
        raise ValueError('normal supplier identities differ')
    sigma = payload['manifests'][cat]['reference']['tiled_knn']['spec']['evaluation']['smoothing_sigma']
    dm = {identity: quarter(m) / cal['dino_p95'] for identity, m in zip(dino.ids, dino.native_maps(sigma))}
    bank = json.loads((folder / 'cnn-normal.json').read_text())['banks']['native']
    output = []
    for i, raw in enumerate(cnn.native_maps(0.)):
        identity = cnn.ids[i]
        shard = folder / 'native/image-checkpoints/validation' / (fingerprint(identity)[:24] + '.npz')
        key = fingerprint({'bank_key': bank['key'], 'bank_sha': bank['bank_sha256'], 'id': identity})
        if not verified(shard, key):
            raise ValueError('normal CNN marker changed')
        with np.load(shard, allow_pickle=False) as z:
            if not np.array_equal(z['map'].astype(np.float32), cnn.raw_maps[i]):
                raise ValueError('normal CNN bundle differs from checkpoint')
        cm = quarter(cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 4.)) / cal['cnn_p95']
        row = records[identity]
        path = base / row['path']
        if hash_file(path) != row['sha256'] or not verified(path, row['key']):
            raise ValueError('normal R20 PCA source changed')
        with np.load(path, allow_pickle=False) as z:
            pm = (z['layer0'] / normal['layer_p95'][0] + z['layer1'] / normal['layer_p95'][1]) / 2 / normal['aggregate_p95']
        b = np.maximum(cm, dm[identity])
        output.append({'id': identity, 'native': list(cnn.native_sizes[i]), 'control': b,
                       'bounded': b + .1 * np.minimum(np.maximum(pm - 1, 0), 3) * (b >= 1)})
    return cnn, output, cal


def pixel_image_counts(binary, truth, label):
    import numpy as np

    reject, label = bool(binary.any()), bool(label)
    return np.array([np.sum(binary & truth), np.sum(binary & ~truth), np.sum(~binary & truth),
                     reject and label, reject and not label, not reject and label, not reject and not label], np.int64)


def summarize_counts(counts):
    tp, fp, fn, itp, ifp, ifn, itn = map(int, counts)
    return {'segf1': 2 * tp / max(1, 2 * tp + fp + fn), 'classf1': 2 * itp / max(1, 2 * itp + ifp + ifn),
            'normal_image_fpr': ifp / max(1, ifp + itn), 'pixel_counts': [tp, fp, fn], 'image_counts': [itp, ifp, ifn, itn]}
