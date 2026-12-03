"""Matched full-frame query, normal-only calibration and exact frozen-map replay."""

from __future__ import annotations

import json
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round3_common import encoder, source_gate


def query(cat, split, payload, directory, make_scorer):
    from dataclasses import replace

    import cv2
    import numpy as np
    import torch
    from ad2_e21_fusion import p95, quarter

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions
    from inspector.models.base import postprocess_map
    from inspector.models.patchcore import score_patches
    from inspector.utils.hashing import hash_file

    model, transform = encoder(payload)
    scorer, names = make_scorer(cat, payload, directory)
    cfg = payload['contract']
    folder = Path(directory) / cat
    root = Path('/data/native-cnn') / cat / 'data'
    old = payload['native_info'][cat]['banks']['native']
    source = Path('/results' + payload['native_directory']) / cat / 'native'
    if hash_file(source / 'bank.npz') != old['bank_sha256']:
        raise ValueError('R3 bank changed')
    with np.load(source / 'bank.npz', allow_pickle=False) as z:
        bank = torch.as_tensor(z['bank'].copy(), device='cuda', dtype=torch.float32)
    if split == 'test_public' and not all(json.loads((Path(directory) / c / 'normal.json').read_text())['passed'] for c in cfg['categories']):
        raise ValueError('all-category normal gate required before public RGB')
    samples = list(discover_split(root, cat, split, layout='mvtec_ad2'))
    if split == 'validation' and any(s.label for s in samples):
        raise ValueError('non-normal calibration')
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == split}
    if {s.rel_id(root) for s in samples} != set(expected):
        raise ValueError('query identities changed')
    records, audits, replay = [], [], []
    all_maps = {n: [] for n in names}
    torch.cuda.reset_peak_memory_stats()
    for i, sample in enumerate(samples):
        identity = sample.rel_id(root)
        if hash_file(sample.image_path) != expected[identity]['sha256']:
            raise ValueError('query RGB changed')
        image = load_image(sample.image_path)
        size = (image.shape[1], image.shape[0])
        with torch.inference_mode():
            descriptors, grid = model.extractor.embed_batch(transform.normalize_image(image)[None])
            q = descriptors[0].float()
            flat, audit = scorer(q, grid)
        if set(flat) != set(names) or not audit['passed']:
            raise ValueError('scorer arithmetic or coverage failed')
        audits.append(audit)
        if split == 'validation' and i < 2:
            fresh = score_patches(q, bank, reweight=False, chunk=1024).patch_scores.cpu().numpy().reshape(grid)
            path = source / 'image-checkpoints/validation' / (fingerprint(identity)[:24] + '.npz')
            if not verified(path, fingerprint({'bank_key': old['key'], 'bank_sha': old['bank_sha256'], 'id': identity})):
                raise ValueError('R3 normal checkpoint incomplete')
            with np.load(path, allow_pickle=False) as z:
                reference = z['map'].astype(np.float32)
            error = float(np.sqrt(np.mean((fresh - reference)**2)) / max(1e-12, np.sqrt(np.mean(reference**2))))
            if error > .001:
                raise ValueError('R3 normal encoder/NN replay failed')
            replay.append(error)
        maps = {}
        for name, values in flat.items():
            raw = values.detach().cpu().numpy().reshape(grid)
            native = postprocess_map(raw, input_size=size, native_size=size, sigma=0.)
            maps[name] = quarter(cv2.GaussianBlur(native.astype(np.float32), (0, 0), 4.))
            if not np.isfinite(maps[name]).all() or np.ptp(maps[name]) <= 0:
                raise ValueError('nonfinite or constant native score map')
        path = folder / split / (fingerprint(identity)[:24] + '.npz')
        key = fingerprint({'payload': payload['identity'], 'id': identity})
        save_npz(path, maps, key)
        records.append({'id': identity, 'label': int(sample.label), 'native': list(size),
                        'path': path.relative_to(Path(directory)).as_posix(), 'key': key, 'sha256': hash_file(path)})
        if split == 'validation':
            for name in names:
                all_maps[name].append(maps[name])
        if i % 16 == 15:
            baseline.results.commit()
        if i % 20 == 0:
            print(f'{cat}/{split}: {cfg["stage"]} {i + 1}/{len(samples)}', flush=True)
        del image, descriptors, q, flat, maps, native
    peak = torch.cuda.max_memory_allocated() / 2**30
    row = {'status': 'completed', 'records': records, 'peak_vram_gib': peak, 'audits': audits}
    if split == 'validation':
        meta = SplitPredictions.load(source, 'validation', root=root)
        if meta.ids != [r['id'] for r in records]:
            raise ValueError('normal ordering changed')
        scales = {k: p95(replace(meta, raw_maps=m, input_sizes=list(meta.native_sizes)), 0.) for k, m in all_maps.items()}
        if any(not np.isfinite(s) or s <= 0 for s in scales.values()):
            raise ValueError('invalid normal P95')
        row.update(passed=len(replay) == 2 and peak <= 20, p95=scales, knn_replay=replay, test_images_opened=0,
                   scope='Normal numerical/coverage/geometry gates; no anomaly accuracy or false-positive guarantee')
    baseline.write_json(folder / ('normal.json' if split == 'validation' else 'inference.json'), row)
    baseline.results.commit()
    return {'passed': row.get('passed', True), 'images': len(records)}


def gate(metrics, cfg, control, candidate):
    from modal_pca_native_fusion_report import decision

    rows = {c: {'control': m[control], 'candidate': m[candidate]} for c, m in metrics.items()}
    return decision({'replay_passed': True, 'categories': rows}, {'categories': cfg['categories'], 'decision': {
        'macro_aupro_delta_min': .015, 'worst_category_aupro_delta_min': -.02, 'regular_shift_macro_delta_min': 0.}})


def evaluate(cat, payload, directory, fusion=False):
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    source_gate(payload)
    cfg = payload['contract']
    base = Path('/results' + payload['control_directory'])
    if hash_file(base / 'replay.json') != payload['control_replay_sha256']:
        raise ValueError('control receipt changed')
    control = json.loads((base / 'replay.json').read_text())['categories'][cat]['records']
    records = {r['id']: r for r in json.loads((Path(directory) / cat / 'inference.json').read_text())['records']}
    seven = {r['id']: r for r in payload['seven_inference'][cat]['records']}
    if set(records) != {r['id'] for r in control} or set(records) != set(seven):
        raise ValueError('candidate/control identities differ')
    names = ['f7', 'combined'] if fusion else ['cnn', 'control', 'f7'] + cfg['map_names']
    acc = {n: accumulators(control) for n in names}
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    primary = cfg['primary_candidate']
    scale = json.loads((Path(directory) / cat / 'normal.json').read_text())['p95'][primary]
    for i, row in enumerate(control):
        new, old7 = records[row['id']], seven[row['id']]
        if any(r['native'] != row['native'] or r['label'] != row['label'] for r in (new, old7)):
            raise ValueError('candidate/control geometry differs')
        paths = [base / row['path'], Path(directory) / new['path'], Path('/results' + payload['seven_directory']) / old7['path']]
        for p, r in zip(paths, (row, new, old7)):
            if hash_file(p) != r['sha256'] or not verified(p, r['key']):
                raise ValueError('scored map blob changed')
        with np.load(paths[0], allow_pickle=False) as z:
            maps = {'cnn': z['cnn'].copy(), 'control': z['control'].copy()}
        with np.load(paths[1], allow_pickle=False) as z:
            maps.update({n: z[n].copy() for n in cfg['map_names']})
        with np.load(paths[2], allow_pickle=False) as z:
            pca = z['pca'].copy()
        b = maps['control']
        maps['f7'] = b + .1 * np.minimum(np.maximum(pca - 1, 0), 3) * (b >= 1)
        if fusion:
            maps['combined'] = maps['f7'] + .1 * np.minimum(np.maximum(maps[primary] / scale - 1, 0), 3) * (b >= 1)
        if any(v.shape != b.shape or not np.isfinite(v).all() for v in maps.values()):
            raise ValueError('invalid quarter map')
        for name in names:
            add_scores(acc[name], maps[name], row, expected)
        if i % 40 == 0:
            print(f'{cat}: score {i + 1}/{len(control)}, fusion={fusion}', flush=True)
    metrics = {n: finish(a) for n, a in acc.items()}
    references = {'f7': payload['seven_reference']['categories'][cat]['bounded']}
    if not fusion:
        references.update(payload['diagnostic_reference']['categories'][cat]['aupro_005'])
    for n in names:
        if n in references and any(abs(metrics[n][s] - references[n][s]) > 1e-10 for s in ('all', 'regular', 'shift')):
            raise ValueError('frozen metric replay failed: ' + n)
    baseline.write_json(Path(directory) / cat / ('fusion.json' if fusion else 'evaluation.json'), metrics)
    baseline.results.commit()
    return metrics
