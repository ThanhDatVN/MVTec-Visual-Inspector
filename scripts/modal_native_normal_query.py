"""Native query features, normal calibration and source replay for R8 scorers."""

from __future__ import annotations

import json
from pathlib import Path


def source_gate(payload):
    from inspector.utils.hashing import hash_file

    for name, digest in payload['sources'].items():
        if hash_file(Path('/workspace/scripts') / name) != digest:
            raise ValueError('registered query source changed')


def compute(cat, split, payload, directory):
    import cv2
    import modal_baseline as baseline
    import numpy as np
    import torch
    from ad2_e21_fusion import p95, quarter
    from modal_head_common import fingerprint, save_npz, verified
    from modal_native_normal_models import residual_scores

    from inspector.data import discover_split
    from inspector.data.transforms import ImageTransform, load_image
    from inspector.evaluate import SplitPredictions
    from inspector.models.base import postprocess_map
    from inspector.models.patchcore import PatchCore, score_patches
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    source_gate(payload)
    seed_everything(0)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    baseline.data.reload()
    fit_root = Path('/results' + payload['fit']['remote_directory'])
    if not json.loads((fit_root / 'result.json').read_text())['passed']:
        raise ValueError('all-category normal fit gate failed')
    fit_info = payload['fit_result']['categories'][cat]
    fit_path = fit_root / cat / 'fit.npz'
    if hash_file(fit_path) != fit_info['fit_sha256'] or not verified(fit_path, fit_info['fit_key']):
        raise ValueError('fitted normal model changed')
    weight = Path('/cache/torch/hub/checkpoints') / payload['checkpoint']['filename']
    if hash_file(weight) != payload['checkpoint']['sha256']:
        raise ValueError('WRN checkpoint changed')
    with np.load(fit_path, allow_pickle=False) as z:
        fitted = {k: z[k].copy() for k in z.files}
    device_models = {k: torch.as_tensor(v, device='cuda', dtype=torch.float32) for k, v in fitted.items()
                     if 'mu' in k or 'basis' in k or 'whitener' in k}
    transform = ImageTransform(mode='none', long_side=None)
    model = PatchCore(transform=transform, backbone='wide_resnet50_2', weights='IMAGENET1K_V1',
                      layers=('layer2',), projection_dim=512, bank_ratio=None, bank_size=10000,
                      patch_pool=3, reweight=False, query_chunk=1024, batch_size=1,
                      feature_dtype='float16', device='cuda', seed=0)
    root = Path('/data/native-cnn') / cat / 'data'
    folder = Path(directory) / cat
    cfg = payload['contract']
    if split == 'test_public':
        normal = [json.loads((Path(directory) / c / 'normal.json').read_text()) for c in cfg['categories']]
        if not all(n['passed'] for n in normal):
            raise ValueError('all-category normal query gate failed')
    samples = list(discover_split(root, cat, split, layout='mvtec_ad2'))
    if split == 'validation' and any(s.label for s in samples):
        raise ValueError('calibration contains anomalies')
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == split}
    source = Path('/results' + payload['native']['remote_directory']) / cat / 'native'
    bank_info = payload['native_info'][cat]['banks']['native']
    if hash_file(source / 'bank.npz') != bank_info['bank_sha256']:
        raise ValueError('R3 bank changed')
    bank = None
    if split == 'validation':
        with np.load(source / 'bank.npz', allow_pickle=False) as z:
            bank = torch.as_tensor(z['bank'].copy(), device='cuda', dtype=torch.float32)
    replay, arithmetic, records = [], [], []
    all_maps = {name: [] for name in ('global', 'local', 'oas')}
    torch.cuda.reset_peak_memory_stats()
    for i, sample in enumerate(samples):
        identity = sample.rel_id(root)
        if identity not in expected or hash_file(sample.image_path) != expected[identity]['sha256']:
            raise ValueError('query identity or pixels changed')
        path = folder / split / (fingerprint(identity)[:24] + '.npz')
        key = fingerprint({'payload': payload['identity'], 'fit_sha256': fit_info['fit_sha256'], 'id': identity})
        # A run is single-attempt: replay checks must execute, rather than be inferred from map caches.
        image = load_image(sample.image_path)
        size = (image.shape[1], image.shape[0])
        descriptors, grid = model.extractor.embed_batch(transform.normalize_image(image)[None])
        queries = descriptors[0].float()
        output = {name: [] for name in all_maps}
        for start in range(0, len(queries), cfg['query_chunk']):
            q = queries[start:start + cfg['query_chunk']]
            xc = q - device_models['global_mu']
            basis = device_models['global_basis']
            output['global'].append((xc - (xc @ basis) @ basis.T).square().sum(1))
            local = []
            for k in range(8):
                xc = q - device_models[f'local_mu{k}']
                basis = device_models[f'local_basis{k}']
                local.append((xc - (xc @ basis) @ basis.T).square().sum(1))
            output['local'].append(torch.stack(local).min(0).values)
            output['oas'].append(((q - device_models['oas_mu']) @ device_models['oas_whitener']).square().sum(1))
        flat = {k: torch.cat(v).cpu().numpy() for k, v in output.items()}
        if split == 'validation' and i < 2:
            qcpu = queries[:64].cpu().numpy().astype(np.float64)
            reference = {'global': residual_scores(qcpu, fitted['global_mu'], fitted['global_basis']),
                         'local': np.stack([residual_scores(qcpu, fitted[f'local_mu{k}'], fitted[f'local_basis{k}']) for k in range(8)]).min(0),
                         'oas': np.square((qcpu - fitted['oas_mu']) @ fitted['oas_whitener']).sum(1)}
            errors = {k: float(np.sqrt(np.mean(np.square(flat[k][:64] - ref))) / max(1e-12, np.sqrt(np.mean(ref**2)))) for k, ref in reference.items()}
            if max(errors.values()) > cfg['normal_gate']['scorer_cpu_gpu_relative_rms_max']:
                raise ValueError('normal CPU/GPU scorer disagreement')
            arithmetic.append(errors)
            fresh = score_patches(queries, bank, reweight=False, chunk=1024).patch_scores.cpu().numpy().reshape(grid)
            shard = source / 'image-checkpoints/validation' / (fingerprint(identity)[:24] + '.npz')
            old_key = fingerprint({'bank_key': bank_info['key'], 'bank_sha': bank_info['bank_sha256'], 'id': identity})
            if not verified(shard, old_key):
                raise ValueError('normal R3 checkpoint incomplete')
            with np.load(shard, allow_pickle=False) as z:
                old = z['map'].astype(np.float32)
            error = float(np.sqrt(np.mean(np.square(fresh - old))) / max(1e-12, np.sqrt(np.mean(old**2))))
            if error > cfg['normal_gate']['knn_relative_rms_max']:
                raise ValueError('normal feature/KNN replay failed')
            replay.append(error)
        maps = {}
        for name, values in flat.items():
            raw = values.reshape(grid)
            native = postprocess_map(raw, input_size=size, native_size=size, sigma=0.)
            maps[name] = quarter(cv2.GaussianBlur(native.astype(np.float32), (0, 0), 4.))
            if not np.isfinite(maps[name]).all() or np.ptp(maps[name]) <= 0:
                raise ValueError('invalid or constant full-frame normal/query map')
        save_npz(path, maps, key)
        records.append({'id': identity, 'label': int(sample.label), 'native': list(size),
                        'path': path.relative_to(Path(directory)).as_posix(), 'key': key, 'sha256': hash_file(path),
                        'mask': str(sample.mask_path) if sample.mask_path else None})
        if split == 'validation':
            for name in all_maps:
                all_maps[name].append(maps[name])
        del image, descriptors, queries, output, flat, native
        if i % 16 == 15:
            baseline.results.commit()
        if i % 20 == 0:
            print(f'{cat}/{split}: native scorers {i + 1}/{len(samples)}', flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    row = {'status': 'completed', 'records': records, 'peak_vram_gib': peak, 'fit_sha256': fit_info['fit_sha256']}
    if split == 'validation':
        raw_metadata = SplitPredictions.load(source, 'validation', root=root)
        if raw_metadata.ids != [r['id'] for r in records]:
            raise ValueError('normal calibration ordering differs')
        from dataclasses import replace

        scales = {k: p95(replace(raw_metadata, raw_maps=maps, input_sizes=list(raw_metadata.native_sizes)), 0.) for k, maps in all_maps.items()}
        if any(not np.isfinite(s) or s <= 0 for s in scales.values()):
            raise ValueError('invalid normal scale')
        passed = len(replay) == 2 and len(arithmetic) == 2 and peak <= cfg['normal_gate']['maximum_vram_gib']
        row.update(passed=passed, p95=scales, knn_replay=replay, scorer_cpu_gpu_errors=arithmetic,
                   test_images_opened=0, gate_scope='numerical and native geometry; no normal false-positive guarantee')
        target = folder / 'normal.json'
    else:
        target = folder / 'inference.json'
    baseline.write_json(target, row)
    baseline.results.commit()
    return {'status': 'completed', 'passed': row.get('passed', True), 'images': len(records)}
