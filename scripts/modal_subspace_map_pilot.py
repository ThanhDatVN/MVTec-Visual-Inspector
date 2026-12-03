"""Bounded full-dimensional PCA/KNN map comparison using frozen normal banks."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from contextlib import suppress
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import reserve_call, retry_failed_controller
from modal_vector_fit import source_gate
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-subspace-map-pilot', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/subspace-map-pilot'
LAUNCH = ROOT / 'launch.json'


def fit_pca(bank, ev):
    import torch

    x = bank.double()
    mu = x.mean(0)
    centered = x - mu
    covariance = centered.T @ centered / (len(x) - 1)
    values, components = torch.linalg.eigh(covariance)
    values, components = values.flip(0).clamp_min(0), components.flip(1)
    if values.sum() <= 0:
        raise ValueError('normal covariance is degenerate')
    k = int(torch.searchsorted(values.cumsum(0) / values.sum(), torch.tensor(ev, dtype=torch.float64, device=x.device))) + 1
    if not 0 < k < x.shape[1]:
        raise ValueError('no nontrivial orthogonal anomaly subspace')
    basis = components[:, :k].contiguous()
    error = float((basis.T @ basis - torch.eye(k, device=x.device, dtype=x.dtype)).abs().max())
    if error > 1e-8:
        raise ValueError('PCA basis is not orthonormal')
    probe = basis[:, 0] * .37 + components[:, k] * .5
    orthogonal_score = float((probe - (probe @ basis) @ basis.T).square().sum())
    residual_energy = float((centered - (centered @ basis) @ basis.T).square().sum() / (len(x) - 1))
    expected_energy = float(values[k:].sum())
    energy_error = abs(residual_energy - expected_energy) / max(1e-12, expected_energy)
    if abs(orthogonal_score - .25) > 1e-8 or energy_error > 1e-8:
        raise ValueError('explicit PCA residual failed closed-form or discarded-energy check')
    return mu, basis, values, {'orthogonality_error': error, 'orthogonal_probe_score_expected_025': orthogonal_score,
                              'discarded_energy_relative_error': energy_error, 'retained_ev': float(values[:k].sum() / values.sum())}


def compute(cat, original, source_directory, cfg, directory):
    import cv2
    import numpy as np
    import torch
    from modal_vector_fit_features import ResidualEncoder, setup
    from modal_vector_residual_model import crop_window, indexed_nn, windows

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    source_gate(original)
    setup(original)
    source = Path(source_directory) / cat
    metadata = json.loads((source / 'bank-metadata.json').read_text())
    if metadata['source_ids'] != original['partitions'][cat]['bank'] or hash_file(source / 'bank.npz') != metadata['sha256']:
        raise ValueError('frozen normal bank provenance differs')
    folder = Path(directory) / cat
    folder.mkdir(parents=True, exist_ok=True)
    encoder = ResidualEncoder()
    encoder.load_bank(source / 'bank.npz')
    key = fingerprint({'original': original, 'bank': metadata['sha256'], 'contract': cfg, 'algorithm': 'orthogonal-map-v1'})
    pca_path = folder / 'pca.npz'
    if not verified(pca_path, key):
        arrays = {}
        for i, bank in enumerate(encoder.dino.banks):
            mu, basis, values, checks = fit_pca(bank, cfg['explained_variance'])
            arrays.update({f'mu{i}': mu.cpu().numpy(), f'basis{i}': basis.cpu().numpy(),
                           f'values{i}': values.cpu().numpy(), f'checks{i}': np.array(json.dumps(checks))})
        save_npz(pca_path, arrays, key)
        baseline.results.commit()
    with np.load(pca_path, allow_pickle=False) as z:
        pca = [(torch.as_tensor(z[f'mu{i}'].copy(), device='cuda'), torch.as_tensor(z[f'basis{i}'].copy(), device='cuda')) for i in range(4)]
        pca_profile = [{'rank': z[f'basis{i}'].shape[1], **json.loads(str(z[f'checks{i}']))} for i in range(4)]
    replay = []

    def maps(image):
        h, w = image.shape[:2]
        output = {name: np.zeros((4, h, w), np.float32) for name in ('knn', 'pca')}
        with torch.no_grad():
            for y, x in windows(h, w):
                grids = encoder.grids(crop_window(image, (y, x)))
                for li, grid in enumerate(grids):
                    q = grid.reshape(1280, -1).T.contiguous()
                    distance, _, centered = indexed_nn(q, encoder.dino.banks[li], encoder.dino.means[li], encoder.dino.bank_norms[li])
                    if len(replay) < 4:
                        old = encoder.dino._nn_distance(li, q)
                        rms = float((distance - old).square().mean().sqrt() / old.square().mean().sqrt().clamp_min(1e-12))
                        if rms > 1e-4:
                            raise ValueError('matched KNN replay failed')
                        replay.append(rms)
                    mu, basis = pca[li]
                    xc = centered.double() - mu
                    residual = xc - (xc @ basis) @ basis.T
                    scores = {'knn': distance / 1280, 'pca': residual.square().sum(1).float()}
                    for name, value in scores.items():
                        native = cv2.resize(value.reshape(40, 40).cpu().numpy(), (1024, 1024), interpolation=cv2.INTER_LINEAR)
                        output[name][li, y[2]:y[3], x[2]:x[3]] = native[y[2] - y[0]:y[3] - y[0], x[2] - x[0]:x[3] - x[0]]
        if any(not np.isfinite(v).all() for v in output.values()):
            raise ValueError('nonfinite native maps')
        return output

    root = original['roots'][cat]
    normalizer_path = folder / 'normalizer.json'
    if normalizer_path.exists():
        normalizer = json.loads(normalizer_path.read_text())
        if normalizer['key'] != key:
            raise ValueError('normal calibration identity differs')
    else:
        values = {name: [[] for _ in range(4)] for name in ('knn', 'pca')}
        validation = discover_split(root, cat, 'validation', layout='mvtec_ad2')
        if validation.n_anomalous:
            raise ValueError('map normalization source contains anomalies')
        for i, sample in enumerate(validation):
            # Memory is bounded by small validation sets; no test feature is opened before normalization commits.
            native = maps(load_image(sample.image_path))
            for name in values:
                for li in range(4):
                    values[name][li].append(native[name][li].ravel())
            if i % 8 == 0:
                print(f'{cat}: PCA/KNN normal calibration {i + 1}/{len(validation)}', flush=True)
        scales = {name: [float(np.percentile(np.concatenate(layer), 95)) for layer in layers] for name, layers in values.items()}
        if any(not np.isfinite(v) or v <= 0 for layer in scales.values() for v in layer):
            raise ValueError('normal map scale is invalid')
        normalizer = {'key': key, 'scales': scales, 'normal_images': len(validation), 'test_features_opened': 0,
                      'knn_replay_rms': replay}
        baseline.write_json(normalizer_path, normalizer)
        baseline.results.commit()
        del values, native
    replay = normalizer['knn_replay_rms']
    normal_peak = torch.cuda.max_memory_allocated() / 2**30
    if len(replay) != 4 or normal_peak > 20:
        raise ValueError('normal-only arithmetic/VRAM feasibility failed before public')
    test = discover_split(root, cat, 'test_public', layout='mvtec_ad2')
    expected = {r['id']: r for r in original['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    if {sample.rel_id(test.root) for sample in test} != set(expected) or len(test) != len(expected):
        raise ValueError('public image identity manifest differs')
    records = []
    for i, sample in enumerate(test):
        identity = sample.rel_id(test.root)
        if int(sample.label) != expected[identity]['label'] or hash_file(sample.image_path) != expected[identity]['sha256']:
            raise ValueError('public image checksum/label manifest differs')
        target = folder / 'maps' / f'{i:04d}.npz'
        sample_key = fingerprint({'key': key, 'normalizer': normalizer, 'id': identity})
        if not verified(target, sample_key):
            native = maps(load_image(sample.image_path))
            fused = {name: (value / np.asarray(normalizer['scales'][name], dtype=np.float32)[:, None, None]).mean(0) for name, value in native.items()}
            save_npz(target, fused, sample_key)
        records.append({'id': identity, 'label': int(sample.label), 'path': target.relative_to(folder).as_posix(),
                        'key': sample_key, 'sha256': hash_file(target), 'mask': str(sample.mask_path) if sample.mask_path else None})
        if i % 8 == 7:
            baseline.results.commit()
        if i % 20 == 0:
            print(f'{cat}: PCA/KNN paired map inference {i + 1}/{len(test)}', flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    if peak > 20:
        raise ValueError('PCA pilot VRAM cap exceeded')
    row = {'category': cat, 'records': records, 'pca_profile': pca_profile, 'pca_sha256': hash_file(pca_path),
           'bank_sha256': metadata['sha256'], 'bank_source_ids': metadata['source_ids'], 'normalizer': normalizer,
           'knn_replay_rms': replay, 'normal_only_peak_vram_gib': normal_peak, 'peak_vram_gib': peak, 'masks_generated': 0, 'key': key}
    baseline.write_json(folder / 'inference.json', row)
    baseline.results.commit()
    return row


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1200, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def infer(cat, original, source_directory, cfg, directory, rates):
    return attempt({'contract': cfg}, directory, cat + '-gpu', 1200, rates['gpu'], lambda: compute(cat, original, source_directory, cfg, directory))


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def evaluate(cat, original, cfg, directory, rates):
    def run():
        import numpy as np
        from PIL import Image

        from inspector.metrics.aupro import PROAccumulator
        from inspector.utils.hashing import hash_file

        folder = Path(directory) / cat
        inference = json.loads((folder / 'inference.json').read_text())
        records = inference['records']
        expected = {r['id']: r for r in original['manifests'][cat]['entries'] if r['split'] == 'test_public'}
        total = 0
        for row in records:
            with np.load(folder / row['path'], allow_pickle=False) as z:
                total += z['knn'].size
        rate = min(1., 2000000 / total)
        pro = {name: {s: PROAccumulator(negative_rate=rate, seed=0) for s in ('all', 'regular', 'shift')} for name in ('knn', 'pca')}
        for row in records:
            path = folder / row['path']
            if hash_file(path) != row['sha256'] or not verified(path, row['key']):
                raise ValueError('saved paired maps changed')
            with np.load(path, allow_pickle=False) as z:
                if row['mask']:
                    if hash_file(Path(row['mask'])) != expected[row['id']]['mask_sha256']:
                        raise ValueError('public ground-truth checksum differs from frozen manifest')
                    with Image.open(row['mask']) as im:
                        truth = np.asarray(im.convert('L')) > 0
                else:
                    truth = np.zeros(z['knn'].shape, dtype=bool)
                for name in pro:
                    for subset in ('all', 'regular' if row['id'].endswith('_regular.png') else 'shift'):
                        pro[name][subset].add(z[name], truth)
        metrics = {name: {s: acc.curves((.05,), num_thresholds=512)[.05].au_pro for s, acc in groups.items()} for name, groups in pro.items()}
        row = {'status': 'evaluated', 'category': cat, 'aupro_005': metrics, 'images': len(records),
               'anchor_context': original['anchor'][cat], 'profile': {k: inference[k] for k in ('pca_profile', 'peak_vram_gib', 'knn_replay_rms', 'pca_sha256', 'bank_sha256')},
               'all_maps_verified_before_scoring': True, 'map_precision': 'float32', 'production_promotion': False}
        baseline.write_json(Path(directory) / f'{cat}-result.json', row)
        baseline.results.commit()
        return row
    return attempt({'contract': cfg}, directory, cat + '-evaluate', 600, rates['cpu'], run)


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(original, source_directory, cfg, directory, rates, resume=False):
    baseline.results.reload()
    folder = Path(directory)
    previous = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else None
    if previous and previous['status'] == 'completed':
        return previous
    calls_path = folder / 'calls.json'
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else {}
    if retry_failed_controller(resume, previous):
        baseline.write_json(folder / ('prior-calls-' + uuid.uuid4().hex[:10] + '.json'), calls)
        calls = {}
    status = {'status': 'running', 'phase': 'await_normal_bank', 'promotion': False}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()
    try:
        reserve_call(folder / 'ledger.jsonl', account=3, action='controller-' + uuid.uuid4().hex[:12], hourly=rates['controller'], seconds=10800, cap=cfg['budget_usd'])
        persist()
        rows = {}
        started = time.monotonic()
        for cat in cfg['categories']:
            while not (Path(source_directory) / cat / 'bank-metadata.json').exists():
                if time.monotonic() - started > 9000:
                    raise TimeoutError('upstream normal bank did not complete')
                time.sleep(30)
                baseline.results.reload()
            result_path = folder / f'{cat}-result.json'
            if result_path.exists():
                rows[cat] = json.loads(result_path.read_text())
                continue
            for stage, fn in (('infer', infer), ('evaluate', evaluate)):
                key = cat + '-' + stage
                status['phase'] = key
                persist()
                if stage == 'infer' and (folder / cat / 'inference.json').exists():
                    continue
                if key not in calls:
                    call = fn.spawn(cat, original, source_directory, cfg, directory, rates) if stage == 'infer' else fn.spawn(cat, original, cfg, directory, rates)
                    calls[key] = call.object_id
                    baseline.write_json(calls_path, calls)
                    baseline.results.commit()
                modal.FunctionCall.from_id(calls[key]).get()
                baseline.results.reload()
            rows[cat] = json.loads(result_path.read_text())
        baseline.write_json(folder / 'result.json', {'status': 'completed', 'categories': rows, 'promotion': False})
        status.update(status='completed', phase='paired_map_development_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(resume: bool = False):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    prior = json.loads((baseline.REPO / 'reports/studies/modal/vector-residual-fit/launch.json').read_text())
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/subspace-map-pilot-v1.json').read_text())
    if cfg['budget_usd'] + cfg['prior_native_and_vector_caps_usd'] > cfg['account_allocation_usd']:
        raise ValueError('account allocation exceeded')
    if float(modal.Workspace.from_context().billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('workspace main cap exceeded')
    live = modal.Workspace.from_context().billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 3 * (rates['gpu'] * 1230 + rates['cpu'] * 630) / 3600 + rates['controller'] * 10830 / 3600
    if planned > cfg['budget_usd']:
        raise ValueError('registered slots exceed cap')
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    directory = '/results/subspace-map-pilot/' + fingerprint({'original': prior['payload'], 'cfg': cfg, 'worker_sha256': source_hash})[:20]
    if resume:
        old = json.loads(LAUNCH.read_text())
        if old['worker_sha256'] != source_hash:
            raise ValueError('explicit execution revision required before resuming changed numerical code')
        directory = '/results' + old['remote_directory']
    call = pipeline.spawn(prior['payload'], '/results' + prior['remote_directory'], cfg, directory, rates, resume=resume)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'call_id': call.object_id, 'contract': cfg,
                               'source_directory': prior['remote_directory'], 'original_payload': prior['payload'], 'rates': rates,
                               'worker_sha256': source_hash, 'planned_reservations_usd': planned})
    print(json.dumps({'call_id': call.object_id, 'cap_usd': cfg['budget_usd'], 'planned_reservations_usd': planned}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    remote = launch['remote_directory']
    paths = ['status.json', 'calls.json', 'result.json', 'ledger.jsonl']
    for cat in launch['contract']['categories']:
        paths += [f'{cat}-result.json', f'{cat}/normalizer.json', f'{cat}/inference.json']
    with suppress(FileNotFoundError):
        paths += ['attempts/' + Path(e.path).name for e in baseline.results.listdir(remote + '/attempts')]
    for name in paths:
        try:
            raw = b''.join(baseline.results.read_file(remote + '/' + name))
        except FileNotFoundError:
            continue
        target = baseline.REPO / 'artifacts/modal/subspace-map-pilot/ledger.jsonl' if name.endswith('.jsonl') else ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print((ROOT / 'status.json').read_text())
