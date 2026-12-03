"""R9: pooled covariance changes the KNN metric, preserving multimodal support."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_native_normal_pilot import gate
from modal_round2_common import reserve_call
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-native-whitened-knn', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/native-whitened-knn'


def check_sources(payload):
    from inspector.utils.hashing import hash_file

    for name, digest in payload['sources'].items():
        if hash_file(Path('/workspace/scripts') / name) != digest:
            raise ValueError('registered metric source changed')


def query(cat, split, payload, directory):
    import cv2
    import numpy as np
    import torch
    from ad2_e21_fusion import p95, quarter

    from inspector.data import discover_split
    from inspector.data.transforms import ImageTransform, load_image
    from inspector.evaluate import SplitPredictions
    from inspector.models.base import postprocess_map
    from inspector.models.patchcore import PatchCore, score_patches
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    check_sources(payload)
    baseline.data.reload()
    seed_everything(0)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if split == 'test_public' and not all(json.loads((Path(directory) / c / 'normal.json').read_text())['passed'] for c in payload['contract']['categories']):
        raise ValueError('all-category normal metric gate failed')
    root = Path('/data/native-cnn') / cat / 'data'
    source = Path('/results' + payload['native_directory']) / cat / 'native'
    info = payload['native_info'][cat]['banks']['native']
    fitted = payload['fit_result']['categories'][cat]
    fit_path = Path('/results' + payload['fit_directory']) / cat / 'fit.npz'
    if hash_file(fit_path) != fitted['fit_sha256'] or hash_file(source / 'bank.npz') != info['bank_sha256']:
        raise ValueError('frozen covariance or KNN bank changed')
    with np.load(fit_path, allow_pickle=False) as z:
        mu, whiten, covariance = (z[k].copy() for k in ('oas_mu', 'oas_whitener', 'oas_covariance'))
    with np.load(source / 'bank.npz', allow_pickle=False) as z:
        original_bank = z['bank'].copy().astype(np.float32)
    mean = torch.as_tensor(mu, device='cuda', dtype=torch.float32)
    whitener = torch.as_tensor(whiten, device='cuda', dtype=torch.float32)
    bank = torch.as_tensor(original_bank, device='cuda')
    transformed_bank = (bank - mean) @ whitener
    weight = Path('/cache/torch/hub/checkpoints') / payload['checkpoint']['filename']
    if hash_file(weight) != payload['checkpoint']['sha256']:
        raise ValueError('WRN weights changed')
    transform = ImageTransform(mode='none', long_side=None)
    model = PatchCore(transform=transform, backbone='wide_resnet50_2', weights='IMAGENET1K_V1',
                      layers=('layer2',), projection_dim=512, bank_ratio=None, bank_size=10000,
                      patch_pool=3, reweight=False, query_chunk=1024, feature_dtype='float16', device='cuda', seed=0)
    samples = list(discover_split(root, cat, split, layout='mvtec_ad2'))
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == split}
    if split == 'validation' and any(s.label for s in samples):
        raise ValueError('normal gate received anomalies')
    records, calibration, replay, arithmetic = [], [], [], []
    torch.cuda.reset_peak_memory_stats()
    for i, sample in enumerate(samples):
        identity = sample.rel_id(root)
        if identity not in expected or hash_file(sample.image_path) != expected[identity]['sha256']:
            raise ValueError('query pixels changed')
        image = load_image(sample.image_path)
        size = (image.shape[1], image.shape[0])
        descriptors, grid = model.extractor.embed_batch(transform.normalize_image(image)[None])
        q = descriptors[0].float()
        white_q = (q - mean) @ whitener
        score = score_patches(white_q, transformed_bank, reweight=False, chunk=1024).patch_scores
        if split == 'validation' and i < 2:
            difference = q[:32].cpu().numpy().astype(np.float64)[:, None] - original_bank[:16].astype(np.float64)[None]
            shape = difference.shape[:2]
            flat = difference.reshape(-1, 512)
            reference = np.sqrt(np.maximum(np.einsum('nd,dn->n', flat, np.linalg.solve(covariance, flat.T)), 0)).reshape(shape)
            observed = torch.cdist(white_q[:32], transformed_bank[:16]).cpu().numpy()
            error = float(np.sqrt(np.mean((observed - reference)**2)) / np.sqrt(np.mean(reference**2)))
            arithmetic.append(error)
            fresh = score_patches(q, bank, reweight=False, chunk=1024).patch_scores.cpu().numpy().reshape(grid)
            shard = source / 'image-checkpoints/validation' / (fingerprint(identity)[:24] + '.npz')
            key = fingerprint({'bank_key': info['key'], 'bank_sha': info['bank_sha256'], 'id': identity})
            if not verified(shard, key):
                raise ValueError('normal checkpoint incomplete')
            with np.load(shard, allow_pickle=False) as z:
                old = z['map'].astype(np.float32)
            replay.append(float(np.sqrt(np.mean((fresh - old)**2)) / np.sqrt(np.mean(old**2))))
        raw = score.cpu().numpy().reshape(grid)
        native = postprocess_map(raw, input_size=size, native_size=size, sigma=0.)
        quarter_map = quarter(cv2.GaussianBlur(native.astype(np.float32), (0, 0), 4.))
        if not np.isfinite(quarter_map).all() or np.ptp(quarter_map) <= 0:
            raise ValueError('invalid native metric map')
        path = Path(directory) / cat / split / (fingerprint(identity)[:24] + '.npz')
        key = fingerprint({'payload': payload['identity'], 'id': identity})
        save_npz(path, {'map': quarter_map}, key)
        records.append({'id': identity, 'label': int(sample.label), 'native': list(size), 'path': path.relative_to(Path(directory)).as_posix(), 'key': key, 'sha256': hash_file(path)})
        if split == 'validation':
            calibration.append(quarter_map)
        del descriptors, q, white_q, image, native
        if i % 16 == 15:
            baseline.results.commit()
        if i % 40 == 0:
            print(f'{cat}/{split}: whitened KNN {i + 1}/{len(samples)}', flush=True)
    row = {'status': 'completed', 'records': records, 'peak_vram_gib': torch.cuda.max_memory_allocated() / 2**30}
    if split == 'validation':
        from dataclasses import replace

        original = SplitPredictions.load(source, 'validation', root=root)
        if original.ids != [r['id'] for r in records]:
            raise ValueError('normal calibration ordering differs')
        scale = p95(replace(original, raw_maps=calibration, input_sizes=list(original.native_sizes)), 0.)
        rule = payload['contract']['normal_gate']
        passed = len(replay) == len(arithmetic) == 2 and max(replay) <= rule['old_knn_relative_rms_max'] and max(arithmetic) <= rule['metric_vs_direct_covariance_solve_relative_rms_max'] and row['peak_vram_gib'] <= rule['maximum_vram_gib'] and np.isfinite(scale) and scale > 0
        row.update(passed=bool(passed), p95=scale, replay=replay, arithmetic_errors=arithmetic, test_images_opened=0)
    baseline.write_json(Path(directory) / cat / ('normal.json' if split == 'validation' else 'inference.json'), row)
    baseline.results.commit()
    return {'status': 'completed', 'passed': row.get('passed', True)}


def evaluate(cat, payload, directory, fusion):
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    check_sources(payload)
    base = Path('/results' + payload['control_directory'])
    if hash_file(base / 'replay.json') != payload['control_replay_sha256']:
        raise ValueError('control receipt changed')
    control = json.loads((base / 'replay.json').read_text())['categories'][cat]['records']
    folder = Path(directory) / cat
    new = {r['id']: r for r in json.loads((folder / 'inference.json').read_text())['records']}
    if set(new) != {r['id'] for r in control}:
        raise ValueError('metric/control IDs differ')
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    names = ('fusion',) if fusion else ('cnn', 'control', 'white')
    acc = {k: accumulators(control) for k in names}
    scale = json.loads((folder / 'normal.json').read_text())['p95']
    for row in control:
        r = new[row['id']]
        a, b = base / row['path'], Path(directory) / r['path']
        if row['native'] != r['native'] or row['label'] != r['label'] or hash_file(a) != row['sha256'] or hash_file(b) != r['sha256'] or not verified(b, r['key']):
            raise ValueError('scored metric input differs')
        with np.load(a, allow_pickle=False) as z:
            maps = {'cnn': z['cnn'].copy(), 'control': z['control'].copy()}
        with np.load(b, allow_pickle=False) as z:
            maps['white'] = z['map'].copy()
        if maps['white'].shape != maps['control'].shape:
            raise ValueError('quarter geometry differs')
        if fusion:
            m = maps['control']
            maps['fusion'] = m + .1 * np.minimum(np.maximum(maps['white'] / scale - 1, 0), 3) * (m >= 1)
        for name in names:
            add_scores(acc[name], maps[name], row, expected)
    metrics = {k: finish(a) for k, a in acc.items()}
    if not fusion:
        reference = payload['reference']['categories'][cat]['aupro_005']
        if any(abs(metrics[k][s] - reference[k][s]) > 1e-10 for k in ('cnn', 'control') for s in ('all', 'regular', 'shift')):
            raise ValueError('frozen control replay failed')
    baseline.write_json(folder / ('fusion.json' if fusion else 'evaluation.json'), metrics)
    baseline.results.commit()
    return metrics


@app.function(gpu='A10', cpu=4, memory=32768, timeout=300, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-normal', 300, hourly, lambda: query(cat, 'validation', payload, directory))


@app.function(gpu='A10', cpu=4, memory=32768, timeout=900, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-public', 900, hourly, lambda: query(cat, 'test_public', payload, directory))


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts, max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly, fusion=False):
    return attempt(payload, directory, cat + ('-fusion' if fusion else '-score'), 600, hourly, lambda: evaluate(cat, payload, directory, fusion))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts, max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    folder = Path(directory)
    cfg = payload['contract']
    status, calls = {'status': 'running', 'phase': 'normal'}, {}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.write_json(folder / 'calls.json', calls)
        baseline.results.commit()

    def call(function, name, *args):
        invocation = function.spawn(*args)
        calls[name], status['phase'] = invocation.object_id, name
        persist()
        out = invocation.get()
        baseline.results.reload()
        return out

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
        primary = gate(metrics, cfg['gate'], 'cnn', 'white')
        result = {'status': 'completed', 'categories': metrics, 'primary_gate': primary, 'fusion_evaluated': False, 'production_promotion': False}
        baseline.write_json(folder / 'standalone.json', result)
        baseline.results.commit()
        if primary['passes_fusion_pilot']:
            fused = {c: call(score, c + '-fusion', c, payload, directory, rates['cpu'], True) for c in cfg['categories']}
            rows = {c: {'control': metrics[c]['control'], 'fusion': fused[c]['fusion']} for c in cfg['categories']}
            result.update(fusion_evaluated=True, fusion=rows, fusion_gate=gate(rows, cfg['gate'], 'control', 'fusion'))
        baseline.write_json(folder / 'result.json', result)
        status.update(status='completed', phase='metric_and_conditional_fusion_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1000])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    prior = baseline.REPO / 'reports/studies/modal'
    old = json.loads((prior / 'native-normal-models/query-launch.json').read_text())['payload']
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/native-whitened-knn-v1.json').read_text())
    names = ['modal_native_whitened_knn.py', 'modal_native_normal_pilot.py', 'modal_pca_native_fusion.py', 'modal_pca_native_fusion_report.py']
    payload = {'contract': cfg, 'native_directory': old['native']['remote_directory'], 'native_info': old['native_info'],
               'fit_directory': old['fit']['remote_directory'], 'fit_result': old['fit_result'], 'checkpoint': old['checkpoint'],
               'manifests': old['manifests'], 'control_directory': old['control_directory'],
               'control_replay_sha256': old['control_replay_sha256'], 'reference': old['diagnostic_reference'],
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    if cfg['prior_account_caps_usd'] + cfg['budget_usd'] > cfg['account_allocation_usd'] or float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('account budget exceeded')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 2 * rates['gpu'] * (330 + 930) / 3600 + 4 * rates['cpu'] * 630 / 3600 + rates['controller'] * 7230 / 3600
    if planned > cfg['budget_usd'] or (ROOT / 'launch.json').exists():
        raise ValueError('budget exceeded or existing launch requires inspection')
    directory = '/results/native-whitened-knn/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_reservations_usd': planned})
    print(json.dumps({'call_id': invocation.object_id, 'planned_usd': planned, 'cap_usd': cfg['budget_usd']}))
