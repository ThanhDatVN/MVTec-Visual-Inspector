"""Matched scalar/vector optimization, holdout calibration and gated inference."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from modal_head_common import fingerprint, save_npz, verified


def models_and_stats(folder, metadata, payload):
    import torch
    from modal_vector_fit_features import load_arrays
    from modal_vector_residual_model import decoder

    normals = [r for r in metadata['records'] if r['role'] == 'head_train' and r['kind'] == 'normal']
    if len(normals) != 32 or len({r['id'] for r in normals}) != 32:
        raise ValueError('normal statistics must use exactly 32 distinct head-training originals')
    stats = {}
    for name in ('scalar', 'vector'):
        total = total_sq = None
        count = 0
        for row in normals:
            a = load_arrays(folder / row['relative_path'])[name].astype(np.float64)
            values, squares = a.sum((2, 3)), np.square(a).sum((2, 3))
            total = values if total is None else total + values
            total_sq = squares if total_sq is None else total_sq + squares
            count += a.shape[2] * a.shape[3]
        mean = total / count
        std = np.sqrt(np.maximum(0, total_sq / count - mean**2))
        stats[name] = {'mean': mean.astype(np.float32), 'std': np.maximum(std, .0001).astype(np.float32)}
    torch.manual_seed(payload['contract']['seed'])
    nets = {'scalar': decoder(2).cuda(), 'vector': decoder(1281).cuda()}
    common = {k: v for k, v in nets['scalar'].state_dict().items() if not k.startswith('projections.')}
    nets['vector'].load_state_dict(common, strict=False)
    if any(sum(p.numel() for p in net.parameters()) > 2000000 for net in nets.values()):
        raise ValueError('head parameter cap exceeded')
    return nets, stats


def checkpoint(path, key, nets, optimizers, meta):
    arrays = {}
    meta = {**meta, 'optimizer_groups': {}, 'optimizer_fields': {}}
    for name, net in nets.items():
        arrays.update({f'{name}/model/{k}': v.detach().cpu().numpy() for k, v in net.state_dict().items()})
        state = optimizers[name].state_dict()
        meta['optimizer_groups'][name] = state['param_groups']
        meta['optimizer_fields'][name] = {str(i): list(v) for i, v in state['state'].items()}
        for i, values in state['state'].items():
            arrays.update({f'{name}/optim/{i}/{k}': v.detach().cpu().numpy() for k, v in values.items()})
    arrays['metadata'] = np.array(json.dumps(meta))
    save_npz(path, arrays, key)


def restore(path, key, nets, optimizers):
    import torch

    if not verified(path, key):
        raise ValueError('checkpoint pointer references an unfinished file')
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['metadata']))
        for name, net in nets.items():
            net.load_state_dict({k: torch.from_numpy(z[f'{name}/model/{k}'].copy()) for k in net.state_dict()})
            state = {int(i): {k: torch.from_numpy(z[f'{name}/optim/{i}/{k}'].copy()) for k in fields}
                     for i, fields in meta['optimizer_fields'][name].items()}
            optimizers[name].load_state_dict({'state': state, 'param_groups': meta['optimizer_groups'][name]})
    return meta


def train(cat, payload, directory):
    import torch
    import torch.nn.functional as F
    from modal_baseline import write_json
    from modal_pilot import results
    from modal_vector_fit_features import DetailEncoder, load_arrays, setup

    from inspector.utils.hashing import hash_file

    setup(payload)
    cfg = payload['contract']
    folder = Path(directory) / cat
    metadata = json.loads((folder / 'cache.json').read_text())
    if hash_file(folder / 'bank.npz') != metadata['bank_sha256']:
        raise ValueError('normal bank changed before training')
    for row in metadata['records']:
        if not verified(folder / row['relative_path'], row['key']) or hash_file(folder / row['relative_path']) != row['sha256']:
            raise ValueError('training cache checksum mismatch')
        if row['id'] in payload['partitions'][cat]['bank']:
            raise ValueError('head original entered the reference bank')
    training = [r for r in metadata['records'] if r['role'] == 'head_train']
    holdout = [r for r in metadata['records'] if r['role'] == 'head_holdout']
    if any(r['kind'] == 'ring' for r in training) or {r['id'] for r in training} & {r['id'] for r in holdout}:
        raise ValueError('synthetic family or original identity leaked into training')
    nets, stats = models_and_stats(folder, metadata, payload)
    stats_path = folder / 'normal-statistics.npz'
    stats_key = fingerprint({'cache': metadata['cache_key'], 'kind': 'normal-statistics-v1'})
    save_npz(stats_path, {f'{name}_{field}': values for name, fields in stats.items() for field, values in fields.items()}, stats_key)
    config = cfg['training']
    optimizers = {name: torch.optim.AdamW(net.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay']) for name, net in nets.items()}
    detail = DetailEncoder()

    @lru_cache(maxsize=8)
    def arrays(path):
        return load_arrays(folder / path)

    def sample(row):
        data = arrays(row['relative_path'])
        if str(data['id']) != row['id'] or str(data['role']) != row['role'] or str(data['kind']) != row['kind']:
            raise ValueError('cached record identity differs')
        inputs = {}
        for name in nets:
            value = (data[name].astype(np.float32) - stats[name]['mean'][:, :, None, None]) / stats[name]['std'][:, :, None, None]
            inputs[name] = [torch.as_tensor(value[i][None], device='cuda') for i in range(4)]
        a, b, rgb = detail(data['rgb'])
        target_native = torch.as_tensor(data['mask'][None, None].astype(np.float32), device='cuda')
        target = F.max_pool2d(target_native, 2)
        return inputs, a, b, rgb, target

    positive = sum(int(arrays(r['relative_path'])['mask'].sum()) for r in training)
    pixels = len(training) * 1024 * 1024
    if positive <= 0:
        raise ValueError('optimizer has no synthetic positive pixels')
    positive_weight = torch.tensor(min(10., (pixels - positive) / positive), device='cuda')

    def loss_fn(logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight)
        probabilities = logits.sigmoid()
        dice = 1 - (2 * (probabilities * target).sum() + 1) / (probabilities.sum() + target.sum() + 1)
        return bce + dice

    validation_ids = set(payload['partitions'][cat]['head_holdout'][:8])
    validation = [r for r in holdout if r['id'] in validation_ids and r['kind'] in ('normal', 'stable0', 'ring')]
    state = {'step': 0, 'curves': [], 'best': {name: {'loss': 1e30, 'path': None, 'step': -1} for name in nets}}
    checkpoint_key = fingerprint({'cache': metadata['cache_key'], 'training': config, 'kind': 'optimizer-v1'})
    pointer = folder / 'checkpoint-latest.json'
    if pointer.exists():
        target = json.loads(pointer.read_text())['path']
        state = restore(folder / target, checkpoint_key, nets, optimizers)
    start = state['step']
    for step in range(start, config['steps'] + 1):
        if step > start:
            selection = int(fingerprint({'category': cat, 'seed': cfg['seed'], 'step': step})[:16], 16) % len(training)
            inputs, a, b, rgb, target = sample(training[selection])
            for name, net in nets.items():
                net.train()
                optimizers[name].zero_grad(set_to_none=True)
                loss = loss_fn(net(inputs[name], a, b, rgb), target)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite optimizer loss')
                loss.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
                    raise ValueError('nonfinite or missing optimizer gradient')
                torch.nn.utils.clip_grad_norm_(net.parameters(), config['gradient_norm_max'])
                optimizers[name].step()
            del inputs, a, b, rgb, target, loss
        if step % config['checkpoint_every'] == 0:
            totals = dict.fromkeys(nets, 0.0)
            for net in nets.values():
                net.eval()
            with torch.no_grad():
                for row in validation:
                    inputs, a, b, rgb, target = sample(row)
                    for name, net in nets.items():
                        totals[name] += float(loss_fn(net(inputs[name], a, b, rgb), target))
            curve = {'step': step, **{name: value / len(validation) for name, value in totals.items()}}
            for name, net in nets.items():
                if curve[name] < state['best'][name]['loss']:
                    target = f'best-{name}-{step:04d}.npz'
                    save_npz(folder / target, {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}, checkpoint_key)
                    state['best'][name] = {'loss': curve[name], 'path': target, 'step': step}
            if not state['curves'] or state['curves'][-1]['step'] != step:
                state['curves'].append(curve)
            state['step'] = step
            path = f'optimizer-checkpoints/step-{step:04d}.npz'
            checkpoint(folder / path, checkpoint_key, nets, optimizers, state)
            write_json(pointer, {'path': path})
            write_json(folder / 'training-progress.json', {'category': cat, 'step': step, 'curves': state['curves'], 'best': state['best']})
            results.commit()
            print(f'{cat}: matched training {json.dumps(curve)}', flush=True)
    for name, net in nets.items():
        path = folder / state['best'][name]['path']
        if not verified(path, checkpoint_key):
            raise ValueError('best fitted weights are missing')
        net.load_state_dict({k: torch.from_numpy(v) for k, v in load_arrays(path).items()})
        net.eval()
    # Fitted weights are frozen and committed before true validation calibration.
    fitted = {'cache_key': metadata['cache_key'], 'bank_sha256': metadata['bank_sha256'], 'optimizer_steps': config['steps'],
              'positive_weight': float(positive_weight), 'best': {name: {**info, 'sha256': hash_file(folder / info['path'])} for name, info in state['best'].items()},
              'statistics_sha256': hash_file(stats_path), 'statistics_source_ids': payload['partitions'][cat]['head_train'], 'checkpoint_key': checkpoint_key}
    write_json(folder / 'fitted-weights.json', fitted)
    results.commit()
    arrays.cache_clear()
    calibration = calibrate_heads(cat, payload, folder, metadata, nets, stats, detail)
    peak = torch.cuda.max_memory_allocated() / 2**30
    if peak > 20:
        raise ValueError('trained head VRAM exceeds normal feasibility envelope')
    row = {'status': 'trained', 'category': cat, 'optimizer_steps_per_head': config['steps'],
           'training_originals': 32, 'heldout_originals': 16, 'bank_originals': 48,
           'best': fitted['best'], 'calibration': calibration, 'calibration_passed': all(v['passed'] for v in calibration.values()),
           'peak_vram_gib': peak, 'test_features_opened': 0, 'curves': state['curves']}
    write_json(folder / 'trained.json', row)
    results.commit()
    return row


def normalized_inputs(data, stats):
    import torch

    return {name: [torch.as_tensor(((data[name][i].astype(np.float32) - s['mean'][i, :, None, None]) / s['std'][i, :, None, None])[None], device='cuda')
                   for i in range(4)] for name, s in stats.items()}


def native_probabilities(rgb, residual, nets, stats, detail):
    import torch
    import torch.nn.functional as F

    inputs = normalized_inputs(residual, stats)
    with torch.no_grad():
        a, b, tensor = detail(rgb)
        return {name: F.interpolate(net(inputs[name], a, b, tensor).sigmoid(), size=(1024, 1024), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
                for name, net in nets.items()}


def image_probabilities(image, encoder, nets, stats, detail):
    from modal_vector_residual_model import crop_window, windows

    h, w = image.shape[:2]
    maps = {name: np.zeros((h, w), dtype=np.float32) for name in nets}
    for y, x in windows(h, w):
        crop = crop_window(image, (y, x))
        residual, _ = encoder.residual(crop)
        probabilities = native_probabilities(crop, residual, nets, stats, detail)
        for name, values in probabilities.items():
            maps[name][y[2]:y[3], x[2]:x[3]] = values[y[2] - y[0]:y[3] - y[0], x[2] - x[0]:x[3] - x[0]]
    return maps


def calibrate_heads(cat, payload, folder, metadata, nets, stats, detail):
    from modal_baseline import write_json
    from modal_pilot import results
    from modal_vector_fit_common import above_counts, calibrate
    from modal_vector_fit_features import ResidualEncoder, load_arrays

    from inspector.data import discover_split
    from inspector.data.transforms import load_image

    thresholds = payload['contract']['calibration']['thresholds']
    normal = {name: [] for name in nets}
    synthetic = {name: [] for name in nets}

    def collect(probabilities, identity, kind, mask=None):
        for name, value in probabilities.items():
            if kind in ('normal', 'gain'):
                normal[name].append({'id': identity, 'family': kind, 'above': above_counts(value, thresholds).tolist(), 'pixels': value.size})
            else:
                synthetic[name].append({'id': identity, 'family': 'ring' if kind == 'ring' else 'stable',
                                        'tp': above_counts(value[mask], thresholds).tolist(),
                                        'fp': above_counts(value[~mask], thresholds).tolist(), 'positives': int(mask.sum())})
    for row in metadata['records']:
        if row['role'] != 'head_holdout':
            continue
        data = load_arrays(folder / row['relative_path'])
        collect(native_probabilities(data['rgb'], data, nets, stats, detail), row['id'], row['kind'], data['mask'].astype(bool))
    encoder = ResidualEncoder()
    encoder.load_bank(folder / 'bank.npz')
    val = discover_split(payload['roots'][cat], cat, 'validation', layout='mvtec_ad2')
    if val.n_anomalous:
        raise ValueError('calibration validation contains anomalies')
    for i, sample in enumerate(val):
        probabilities = image_probabilities(load_image(sample.image_path), encoder, nets, stats, detail)
        collect(probabilities, sample.rel_id(val.root), 'normal')
        if i % 8 == 0:
            print(f'{cat}: true-normal calibration {i + 1}/{len(val)}', flush=True)
    for name in nets:
        write_json(folder / f'{name}-calibration-curves.json', {'normal': normal[name], 'synthetic': synthetic[name]})
    selected = {name: calibrate(normal[name], synthetic[name], payload['contract']['calibration']) for name in nets}
    write_json(folder / 'calibration.json', selected)
    results.commit()
    return selected


def infer_public(cat, payload, directory):
    import torch
    from modal_baseline import write_json
    from modal_pilot import results
    from modal_vector_fit_features import DetailEncoder, ResidualEncoder, load_arrays, setup
    from modal_vector_residual_model import decoder
    from PIL import Image

    from inspector.data import discover_split
    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    setup(payload)
    folder = Path(directory) / cat
    fit = json.loads((folder / 'trained.json').read_text())
    if not fit['calibration_passed']:
        raise ValueError('public feature access forbidden after calibration failure')
    fitted = json.loads((folder / 'fitted-weights.json').read_text())
    metadata = json.loads((folder / 'cache.json').read_text())
    if hash_file(folder / 'bank.npz') != fitted['bank_sha256'] or hash_file(folder / 'normal-statistics.npz') != fitted['statistics_sha256']:
        raise ValueError('frozen bank/statistics changed before public inference')
    stats_raw = load_arrays(folder / 'normal-statistics.npz')
    stats = {name: {field: stats_raw[f'{name}_{field}'] for field in ('mean', 'std')} for name in ('scalar', 'vector')}
    nets = {'scalar': decoder(2).cuda(), 'vector': decoder(1281).cuda()}
    for name, net in nets.items():
        path = folder / fitted['best'][name]['path']
        if hash_file(path) != fitted['best'][name]['sha256']:
            raise ValueError('fitted weights changed before public inference')
        net.load_state_dict({k: torch.from_numpy(v) for k, v in load_arrays(path).items()})
        net.eval()
    encoder, detail = ResidualEncoder(), DetailEncoder()
    encoder.load_bank(folder / 'bank.npz')
    test = discover_split(payload['roots'][cat], cat, 'test_public', layout='mvtec_ad2')
    records = []
    frozen_key = fingerprint({'cache_key': metadata['cache_key'], 'fitted': fitted, 'calibration': fit['calibration']})
    for i, sample in enumerate(test):
        identity = sample.rel_id(test.root)
        target = folder / 'public-checkpoints' / f'{i:04d}.npz'
        key = fingerprint({'fitted': frozen_key, 'id': identity})
        if not verified(target, key):
            probabilities = image_probabilities(load_image(sample.image_path), encoder, nets, stats, detail)
            arrays = {}
            for name, value in probabilities.items():
                arrays[name + '_map'] = value.astype(np.float16)
                arrays[name + '_mask'] = (value > fit['calibration'][name]['threshold']).astype(np.uint8)
            save_npz(target, arrays, key)
        data = load_arrays(target)
        for name in nets:
            path = folder / 'public-masks' / name / f'{i:04d}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(data[name + '_mask'] * np.uint8(255)).save(path)
        records.append({'id': identity, 'label': int(sample.label), 'checkpoint': target.relative_to(folder).as_posix(),
                        'key': key, 'sha256': hash_file(target), 'mask': str(sample.mask_path) if sample.mask_path else None})
        if i % 8 == 7:
            results.commit()
        if i % 20 == 0:
            print(f'{cat}: paired public inference {i + 1}/{len(test)}', flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    if peak > 20:
        raise ValueError('public inference exceeded the registered VRAM gate')
    write_json(folder / 'public-inference.json', {'records': records, 'fitted_key': frozen_key, 'peak_vram_gib': peak})
    results.commit()
    return {'status': 'inferred', 'category': cat, 'images': len(records), 'frozen_before_test': True,
            'fitted_key': frozen_key, 'peak_vram_gib': peak}
