"""R11 numerical fork: only data-root routing changes; native score is unchanged."""
from __future__ import annotations

import json
from pathlib import Path

from modal_dinov3_7b_maps import features, score, setup


def compute(cat, split, payload, directory):
    import modal_baseline as baseline
    import numpy as np
    import torch
    from ad2_e21_fusion import p95
    from modal_head_common import fingerprint, save_npz, verified
    from modal_streaming_moments import merge_moments

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions
    from inspector.utils.hashing import hash_file

    baseline.data.reload()
    model = setup(payload)
    cfg = payload['contract']
    folder = Path(directory) / cat
    root = Path(payload['data_root']) / cat / 'data'
    entries = {r['id']: r for r in payload['manifests'][cat]['entries']}
    fitted, checks = [], []
    fit_path = folder / 'pca.npz'
    fit_key = fingerprint({'payload': payload['identity'], 'category': cat, 'normal_ids': payload['normal_ids'][cat]})
    torch.cuda.reset_peak_memory_stats()
    if split == 'validation':
        moments = [None, None]
        for i, identity in enumerate(payload['normal_ids'][cat]):
            row, path = entries[identity], root / identity
            if row['label'] or row['split'] != 'train' or hash_file(path) != row['sha256']:
                raise ValueError('PCA fit received changed or anomalous normal')
            query, _, _, _ = features(model, load_image(path))
            for li, values in enumerate(query):
                moments[li] = merge_moments(moments[li], values.double())
            if i % 16 == 0:
                print(f'{cat}: 7B streaming normals {i + 1}/64', flush=True)
            del query
        arrays = {}
        for li, (count, mean, moment) in enumerate(moments):
            covariance = moment / (count - 1)
            values, vectors = torch.linalg.eigh(covariance)
            values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
            rank = int(torch.searchsorted(values.cumsum(0) / values.sum(), torch.tensor(.99, dtype=torch.float64, device='cuda'))) + 1
            if not 0 < rank < 4096 or not torch.isfinite(values).all():
                raise ValueError('invalid native 7B residual subspace')
            basis = vectors[:, :rank].contiguous()
            orthogonal = float((basis.T @ basis - torch.eye(rank, dtype=torch.float64, device='cuda')).abs().max())
            probe = basis[:, 0] * .37 + vectors[:, rank] * .5
            probe_score = float((probe - (probe @ basis) @ basis.T).square().sum())
            observed = torch.trace(covariance) - torch.trace(basis.T @ covariance @ basis)
            expected = values[rank:].sum()
            energy_error = float((observed - expected).abs() / expected.clamp_min(1e-12))
            if max(orthogonal, abs(probe_score - .25), energy_error) > cfg['normal_gate']['pca_checks_tolerance']:
                raise ValueError('7B PCA float64 numerical check failed')
            fitted.append((mean, basis))
            checks.append({'normal_tokens': count, 'rank': rank, 'orthogonality_error': orthogonal,
                           'probe_expected_025': probe_score, 'energy_relative_error': energy_error})
            arrays.update({f'mean{li}': mean.cpu().numpy(), f'basis{li}': basis.cpu().numpy(), f'values{li}': values.cpu().numpy()})
        save_npz(fit_path, arrays, fit_key)
        baseline.write_json(folder / 'fit.json', {'key': fit_key, 'sha256': hash_file(fit_path), 'checks': checks,
                            'normal_originals': len(payload['normal_ids'][cat]), 'test_images_opened': 0})
        baseline.results.commit()
        del moments, arrays, covariance, vectors, values, moment
        torch.cuda.empty_cache()
    else:
        if not all(json.loads((Path(directory) / c / 'normal.json').read_text())['passed'] for c in cfg['categories']):
            raise ValueError('all-category normal PCA gate failed')
        receipt = json.loads((folder / 'fit.json').read_text())
        if hash_file(fit_path) != receipt['sha256'] or not verified(fit_path, fit_key):
            raise ValueError('native 7B PCA binary changed')
        with np.load(fit_path, allow_pickle=False) as z:
            fitted = [(torch.as_tensor(z[f'mean{i}'].copy(), device='cuda'), torch.as_tensor(z[f'basis{i}'].copy(), device='cuda')) for i in range(2)]
        normalization = json.loads((folder / 'normal.json').read_text())
    samples = list(discover_split(root, cat, split, layout='mvtec_ad2'))
    if split == 'validation' and any(s.label for s in samples):
        raise ValueError('normal calibration contains anomalies')
    records, calibration = [], [[], []]
    for i, sample in enumerate(samples):
        identity = sample.rel_id(root)
        if entries[identity]['split'] != split or hash_file(sample.image_path) != entries[identity]['sha256']:
            raise ValueError('native 7B query identity or RGB changed')
        layer_maps, size = score(model, load_image(sample.image_path), fitted, cfg)
        if split == 'validation':
            for li, m in enumerate(layer_maps):
                calibration[li].append(m)
            arrays = {f'layer{li}': m for li, m in enumerate(layer_maps)}
        else:
            combined = sum(m / scale for m, scale in zip(layer_maps, normalization['layer_p95'])) / 2
            arrays = {'pca': (combined / normalization['aggregate_p95']).astype(np.float32)}
        path = folder / split / (fingerprint(identity)[:24] + '.npz')
        key = fingerprint({'fit': fit_key, 'split': split, 'id': identity})
        save_npz(path, arrays, key)
        records.append({'id': identity, 'label': int(sample.label), 'native': list(size), 'path': path.relative_to(Path(directory)).as_posix(), 'key': key, 'sha256': hash_file(path)})
        if i % 16 == 15:
            baseline.results.commit()
        if i % 32 == 0:
            print(f'{cat}/{split}: native7B maps {i + 1}/{len(samples)}', flush=True)
    row = {'status': 'completed', 'records': records, 'peak_vram_gib': torch.cuda.max_memory_allocated() / 2**30}
    if split == 'validation':
        from dataclasses import replace

        old = Path('/results' + payload['native_directory']) / cat / 'native'
        metadata = SplitPredictions.load(old, 'validation', root=root)
        if metadata.ids != [r['id'] for r in records]:
            raise ValueError('normal metadata ordering differs')
        scales = [p95(replace(metadata, raw_maps=maps, input_sizes=list(metadata.native_sizes)), 0.) for maps in calibration]
        combined = [(a / scales[0] + b / scales[1]) / 2 for a, b in zip(*calibration)]
        aggregate = p95(replace(metadata, raw_maps=combined, input_sizes=list(metadata.native_sizes)), 0.)
        passed = row['peak_vram_gib'] <= cfg['normal_gate']['maximum_vram_gib'] and all(np.isfinite(s) and s > 0 for s in [*scales, aggregate])
        row.update(passed=bool(passed), layer_p95=scales, aggregate_p95=aggregate, checks=checks,
                   test_images_opened=0, scope='normal arithmetic/geometry/scales, not a normal FPR guarantee')
    baseline.write_json(folder / ('normal.json' if split == 'validation' else 'inference.json'), row)
    baseline.results.commit()
    return {'status': 'completed', 'passed': row.get('passed', True)}
