"""Shared, source-pinned Round 3 experiment support; imports stay cloud-local."""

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

HISTORICAL = ['native-cnn-pilot/budget-ledger.json', 'vector-residual-smoke/budget-ledger.json',
              'vector-residual-fit/budget-ledger.json', 'subspace-map-pilot/budget-ledger.json',
              'pca-native-fusion/budget-ledger.json', 'fusion-source-diagnostic/budget-ledger.json',
              'native-normal-models/fit-budget-ledger.json', 'native-normal-models/query-budget-ledger.json',
              'native-whitened-knn/query-budget-ledger.json', 'dinov3-7b-normal-profile/query-budget-ledger.json',
              'dinov3-7b-map-pilot/query-budget-ledger.json']
CAPS = {'round3-normal-pairs': .7, 'round3-context': 1.6, 'round3-adapter': 1.6, 'round3-decoder': 2.1}


def launch_payload(study, source_names):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account3 via modal_env')
    root = baseline.REPO / 'reports/studies/modal'
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal' / (study + '-v1.json')).read_text())
    native = json.loads((root / 'native-cnn-pilot/launch.json').read_text())
    control = json.loads((root / 'pca-native-fusion/launch.json').read_text())
    seven = json.loads((root / 'dinov3-7b-map-pilot/launch.json').read_text())
    payload = {'contract': cfg, 'native_directory': native['remote_directory'],
               'native_info': {c: json.loads((root / 'native-cnn-pilot' / (c + '-inference.json')).read_text()) for c in cfg['categories']},
               'checkpoint': native['payload']['checkpoint'], 'manifests': native['payload']['manifests'],
               'control_directory': control['remote_directory'],
               'control_replay_sha256': hashlib.sha256((root / 'pca-native-fusion/replay.json').read_bytes()).hexdigest(),
               'diagnostic_reference': json.loads((root / 'fusion-source-diagnostic/result.json').read_text()),
               'seven_directory': seven['remote_directory'],
               'seven_inference': {c: json.loads((root / 'dinov3-7b-map-pilot' / c / 'inference.json').read_text()) for c in cfg['categories']},
               'seven_normal': {c: json.loads((root / 'dinov3-7b-map-pilot' / c / 'normal.json').read_text()) for c in cfg['categories']},
               'seven_reference': json.loads((root / 'dinov3-7b-map-pilot/query-result.json').read_text()),
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in source_names}}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    receipts, held = {}, 0.
    for name in HISTORICAL:
        path = root / name
        row = json.loads(path.read_text())
        value = sum(a['reserved_usd'] for a in row) if isinstance(row, list) else row['held_reservations_usd']
        held += value
        receipts[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'held_usd': value}
    # Closed experiment caps are released; every actual reservation, including failed
    # and unmatched preempted calls, remains held. R10 combined receipt already
    # includes its failure snapshot: counting the snapshot again would duplicate it.
    if cfg['budget_usd'] != CAPS[study] or held + sum(CAPS.values()) + 1 > 24 or gross + sum(CAPS.values()) + 1 > 25:
        raise ValueError('account budget reconciliation failed')
    apps = json.loads(__import__('subprocess').check_output([__import__('sys').executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
    allowed = {'mvi-' + s for s in CAPS}
    if any(int(a['tasks']) and str(a.get('description', '')).startswith('mvi-') and a.get('description') not in allowed for a in apps):
        raise ValueError('older MVI tasks still active')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .5 * mem}
    audit = {'historical_receipts': receipts, 'historical_held_usd': held, 'new_caps': CAPS,
             'unmetered_reserve_usd': 1, 'allocation_usd': 24, 'main_cap_usd': 25, 'gross_before_usd': gross,
             'duplicate_failure_snapshot_excluded': 'dinov3-7b-normal-profile/query-failure-budget-ledger.json'}
    return payload, rates, audit


def source_gate(payload):
    from inspector.utils.hashing import hash_file

    for name, digest in payload['sources'].items():
        if hash_file(Path('/workspace/scripts') / name) != digest:
            raise ValueError('registered source changed: ' + name)


def attempt(payload, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    source_gate(payload)
    action = stage + '-' + uuid.uuid4().hex[:12]
    reserve_call(Path(directory) / 'ledger.jsonl', account=payload['contract']['account'], action=action,
                 hourly=hourly, seconds=seconds, cap=payload['contract']['budget_usd'])
    baseline.results.commit()
    started = time.perf_counter()
    try:
        row = function()
        state, error = 'completed', None
    except Exception as exc:
        row, state, error = None, 'failed', f'{type(exc).__name__}: {str(exc)[:1200]}'
    baseline.write_json(Path(directory) / 'attempts' / (action + '.json'),
                        {'stage': stage, 'status': state, 'seconds': time.perf_counter() - started,
                         'hourly_usd': hourly, 'error': error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return row


def encoder(payload):
    import cv2
    import torch
    from modal_pilot import cache

    from inspector.data.transforms import ImageTransform
    from inspector.models.patchcore import PatchCore
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    source_gate(payload)
    baseline.data.reload()
    cache.reload()
    seed_everything(0)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hash_file(Path('/cache/torch/hub/checkpoints') / payload['checkpoint']['filename']) != payload['checkpoint']['sha256']:
        raise ValueError('WRN checkpoint changed')
    transform = ImageTransform(mode='none', long_side=None)
    model = PatchCore(transform=transform, backbone='wide_resnet50_2', weights='IMAGENET1K_V1',
                      layers=('layer2',), projection_dim=512, bank_ratio=None, bank_size=10000,
                      patch_pool=3, reweight=False, query_chunk=1024, batch_size=1,
                      feature_dtype='float16', device='cuda', seed=0)
    return model, transform


def load_pool(cat, payload):
    import numpy as np

    from inspector.utils.hashing import hash_file

    old = payload['native_info'][cat]['banks']['native']
    source = Path('/results' + payload['native_directory']) / cat / 'native'
    if hash_file(source / 'bank.npz') != old['bank_sha256']:
        raise ValueError('R3 bank changed')
    candidates, receipts = [], []
    for identity in old['normal_ids']:
        path = source / 'normal-candidates' / (fingerprint(identity)[:24] + '.npz')
        if not verified(path, fingerprint({'bank_key': old['key'], 'id': identity})):
            raise ValueError('R3 candidate marker changed')
        with np.load(path, allow_pickle=False) as z:
            rows = z['features'].copy()
        if rows.shape != (1024, 512) or not np.isfinite(rows).all():
            raise ValueError('unexpected normal feature geometry')
        candidates.append(rows)
        receipts.append({'id': identity, 'sha256': hash_file(path)})
    x = np.concatenate(candidates)
    with np.load(source / 'bank.npz', allow_pickle=False) as z:
        indices = z['candidate_indices'].copy()
        if not np.array_equal(x[indices], z['bank']):
            raise ValueError('R3 bank not reproduced by candidate indices')
    return x, indices, receipts
