"""A matched LR2/CNN pilot: identical crops, synthetic holdout and frozen full-bank features."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

from modal_head_common import fingerprint, head_holdout, require_head_group


def train(cache: Path, payload: dict, output: Path) -> dict:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from ad2_e14_capture_conditions import parse
    from ad2_e23_fusion_head import quarter_channels
    from modal_head_cache import finished

    from inspector.evaluate import EvalConfig, SplitPredictions, evaluate, image_metrics
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    seed_everything(payload['contract']['seed'])
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    config = payload['contract']['heads']
    category = payload['contract']['category']
    key = json.loads((cache / 'prepared.json').read_text())['cache_key']
    output.mkdir(parents=True, exist_ok=True)
    for group in ('fold-0', 'fold-1', 'full'):
        if not finished(cache / group / 'complete.json', key):
            raise ValueError('training requires all three verified feature cache groups')

    def read(path):
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}

    def scales(directory):
        # Keep only validation maps; no full/test_public feature enters training or normalization.
        rows = [quarter_channels(read(p)) for p in sorted(directory.glob('*.npz'))]
        five = np.array([np.quantile(np.concatenate([r[c].ravel() for r in rows]), .95) for c in range(5)])
        two = np.array([np.quantile(np.concatenate([r[:4].mean(0).ravel() for r in rows]), .95), five[4]])
        return np.maximum(five, 1e-8).astype(np.float32), np.maximum(two, 1e-8).astype(np.float32)

    norms = {name: scales(cache / name / 'validation') for name in ('fold-0', 'fold-1', 'full')}
    records = []
    for fold in (0, 1):
        marker = json.loads((cache / f'fold-{fold}/complete.json').read_text())
        if set(marker['fit_ids']).intersection(marker['held_ids']):
            raise ValueError('head images entered their own feature bank')
        for group in ('head', 'synthetic'):
            require_head_group(group)
            for path in sorted((cache / f'fold-{fold}' / group).glob('*.npz')):
                with np.load(path, allow_pickle=False) as z:
                    identity = str(z['id'])
                    if identity not in marker['held_ids'] or str(z['group']) != group:
                        raise ValueError('feature shard is outside its held-out training fold')
                records.append({'path': path, 'id': identity, 'fold': f'fold-{fold}', 'group': group})
    held_ids = head_holdout([r['id'] for r in records], category, config['synthetic_holdout_fraction'])
    training = [i for i, r in enumerate(records) if r['id'] not in held_ids]
    validation = [i for i, r in enumerate(records) if r['id'] in held_ids]
    if not training or not validation:
        raise ValueError('synthetic train/validation split is empty')

    @lru_cache(maxsize=32)
    def arrays(index):
        record = records[index]
        z = read(record['path'])
        channels = quarter_channels(z)
        five, two = norms[record['fold']]
        cnn = channels / five[:, None, None]
        pair = np.stack([channels[:4].mean(0), channels[4]]) / two[:, None, None]
        lr = np.concatenate([pair, np.stack([cv2.dilate(c, np.ones((3, 3), np.uint8)) for c in pair])])
        mask = z['mask'].astype(bool) if 'mask' in z else np.zeros(channels.shape[1:], bool)
        if mask.shape != channels.shape[1:]:
            raise ValueError('synthetic mask and head feature map are unaligned')
        return lr.astype(np.float32), cnn.astype(np.float32), mask

    def batch(indices, tag, count):
        rng = np.random.default_rng(int(fingerprint({'seed': payload['contract']['seed'],
                                                    'category': category, 'tag': tag})[:16], 16))
        got = {'lr2': [], 'cnn5': [], 'cnn2': [], 'mask': []}
        size = config['crop_size']
        for _ in range(count):
            lr, cnn, mask = arrays(indices[int(rng.integers(len(indices)))])
            h, w = mask.shape
            if mask.any() and rng.random() < config['positive_center_probability']:
                pixel = int(rng.choice(np.flatnonzero(mask)))
                cy, cx = divmod(pixel, w)
            else:
                cy, cx = int(rng.integers(h)), int(rng.integers(w))
            y, x = min(max(0, cy - size // 2), max(0, h - size)), min(max(0, cx - size // 2), max(0, w - size))
            for name, value in (('lr2', lr), ('cnn5', cnn), ('cnn2', lr[:2])):
                crop = value[:, y:y + size, x:x + size]
                got[name].append(np.pad(crop, ((0, 0), (0, size - crop.shape[1]),
                                               (0, size - crop.shape[2])), mode='edge'))
            crop = mask[y:y + size, x:x + size]
            got['mask'].append(np.pad(crop, ((0, size - crop.shape[0]), (0, size - crop.shape[1]))))
        return {name: np.stack(value).astype(np.float32) for name, value in got.items()}

    statistics = batch(training, 'training-statistics', config['statistics_crops'])
    centers = {name: statistics[name].mean((0, 2, 3), dtype=np.float64).astype(np.float32)
               for name in config['models']}
    spreads = {name: np.maximum(statistics[name].std((0, 2, 3), dtype=np.float64), 1e-6).astype(np.float32)
               for name in config['models']}
    positive = float(statistics['mask'].sum())
    if positive == 0:
        raise ValueError('synthetic training crops contain no positive pixels')
    positive_weight = min(config['maximum_positive_weight'], (statistics['mask'].size - positive) / positive)
    del statistics
    valid = batch(validation, 'frozen-synthetic-validation', config['validation_crops'])
    nets, optimizers, best, curves = {}, {}, {}, []
    for name in config['models']:
        torch.manual_seed(payload['contract']['seed'])
        net = torch.nn.Conv2d(4, 1, 1) if name == 'lr2' else torch.nn.Sequential(
            torch.nn.Conv2d(2 if name == 'cnn2' else 5, 16, 3, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(16, 1, 1))
        if sum(p.numel() for p in net.parameters()) > config['max_parameters']:
            raise ValueError('pilot head exceeds the frozen parameter budget')
        nets[name] = net
        optimizers[name] = torch.optim.Adam(net.parameters(), lr=config['lr'][name], weight_decay=config['weight_decay'])
        best[name] = {'loss': float('inf'), 'step': -1, 'state': None}
    positive_weight = torch.tensor(positive_weight, dtype=torch.float32)

    def tensors(data, name):
        x = (data[name] - centers[name][None, :, None, None]) / spreads[name][None, :, None, None]
        return torch.from_numpy(x), torch.from_numpy(data['mask'][:, None])

    vx = {name: tensors(valid, name)[0] for name in nets}
    vy = torch.from_numpy(valid['mask'][:, None])
    for step in range(config['steps'] + 1):
        if step:
            data = batch(training, f'train-step-{step}', config['batch_size'])
            for name, net in nets.items():
                x, y = tensors(data, name)
                net.train()
                optimizers[name].zero_grad()
                loss = F.binary_cross_entropy_with_logits(net(x), y, pos_weight=positive_weight)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite head training loss')
                loss.backward()
                optimizers[name].step()
        if step % config['validation_every'] == 0:
            row = {'step': step}
            for name, net in nets.items():
                net.eval()
                total = 0.
                with torch.inference_mode():
                    for i in range(0, len(vy), config['batch_size']):
                        loss = F.binary_cross_entropy_with_logits(net(vx[name][i:i + config['batch_size']]),
                            vy[i:i + config['batch_size']], pos_weight=positive_weight, reduction='sum')
                        total += float(loss)
                value = total / vy.numel()
                row[name] = value
                if value < best[name]['loss']:
                    best[name] = {'loss': value, 'step': step,
                                  'state': {k: v.detach().clone() for k, v in net.state_dict().items()}}
            curves.append(row)
            print(json.dumps(row), flush=True)

    artifact = {'cache_key': key, 'contract': payload['contract'], 'synthetic_holdout_ids': sorted(held_ids),
                'training_images': len({r['id'] for r in records if r['id'] not in held_ids}),
                'synthetic_holdout_images': len(held_ids), 'positive_weight': float(positive_weight),
                'centers': {k: v.tolist() for k, v in centers.items()},
                'spreads': {k: v.tolist() for k, v in spreads.items()},
                'scales': {k: [a.tolist() for a in v] for k, v in norms.items()}, 'curves': curves, 'heads': {}}
    thresholds = {}
    for name, net in nets.items():
        net.load_state_dict(best[name]['state'])
        net.eval()
        with torch.inference_mode():
            probabilities = torch.sigmoid(net(vx[name])).numpy().ravel()
        labels = valid['mask'].ravel().astype(bool)
        choices = []
        for threshold in np.linspace(0., 1., 101):
            pred = probabilities > threshold
            tp, fp, fn = np.sum(pred & labels), np.sum(pred & ~labels), np.sum(~pred & labels)
            choices.append(2 * tp / max(1, 2 * tp + fp + fn))
        thresholds[name] = float(np.linspace(0., 1., 101)[int(np.argmax(choices))])
        path = output / f'{name}-weights.npz'
        with path.open('wb') as stream:
            np.savez(stream, **{k: v.numpy() for k, v in best[name]['state'].items()})
        artifact['heads'][name] = {'best_step': best[name]['step'], 'validation_bce': best[name]['loss'],
                                   'parameters': sum(p.numel() for p in net.parameters()),
                                   'weights_sha256': hash_file(path), 'synthetic_threshold': thresholds[name]}
    # The fitted heads and their selection evidence are frozen before loading test features/labels.
    (output / 'trained-heads.json').write_text(json.dumps(artifact, indent=2))
    arrays.cache_clear()

    def full_features(z):
        channels = quarter_channels(z)
        five, two = norms['full']
        cnn = channels / five[:, None, None]
        pair = np.stack([channels[:4].mean(0), channels[4]]) / two[:, None, None]
        lr = np.concatenate([pair, np.stack([cv2.dilate(c, np.ones((3, 3), np.uint8)) for c in pair])])
        return {'lr2': lr.astype(np.float32), 'cnn5': cnn.astype(np.float32), 'cnn2': pair.astype(np.float32)}

    predictions = {name: {} for name in nets}
    data_root = Path('/data/baseline') / category / 'data'
    for split in ('validation', 'test_public'):
        metadata, maps = [], {name: [] for name in nets}
        for path in sorted((cache / 'full' / split).glob('*.npz')):
            z = read(path)
            features = full_features(z)
            metadata.append({'id': str(z['id']), 'label': int(z['label']),
                             'native': tuple(int(v) for v in z['native']), 'mask': str(z['mask_path'])})
            for name, net in nets.items():
                x = (features[name] - centers[name][:, None, None]) / spreads[name][:, None, None]
                with torch.inference_mode():
                    maps[name].append(torch.sigmoid(net(torch.from_numpy(x[None])))[0, 0].numpy())
        order = sorted(range(len(metadata)), key=lambda i: metadata[i]['id'])
        for name in nets:
            selected = [metadata[i] for i in order]
            raw_maps = [maps[name][i] for i in order]
            split_ = SplitPredictions(split=split, ids=[r['id'] for r in selected],
                labels=np.array([r['label'] for r in selected]), defect_types=[''] * len(selected),
                scores=np.array([float(m.max()) for m in raw_maps]), raw_maps=raw_maps,
                input_sizes=[r['native'] for r in selected], native_sizes=[r['native'] for r in selected],
                mask_paths=[str(data_root / r['mask']) if r['mask'] else None for r in selected])
            split_.save(output / name, relative_to=data_root)
            predictions[name][split] = SplitPredictions.load(output / name, split, root=data_root)

    def subset(split, keep):
        indices = list(np.flatnonzero(keep))
        return SplitPredictions(split=split.split, ids=[split.ids[i] for i in indices], labels=split.labels[keep],
            defect_types=[split.defect_types[i] for i in indices], scores=split.scores[keep],
            raw_maps=[split.raw_maps[i] for i in indices], input_sizes=[split.input_sizes[i] for i in indices],
            native_sizes=[split.native_sizes[i] for i in indices], mask_paths=[split.mask_paths[i] for i in indices])

    rows = {}
    evaluator = EvalConfig(smoothing_sigma=0., report_oracle=False)
    for name in nets:
        val, test = predictions[name]['validation'], predictions[name]['test_public']
        _, conditions, _, _ = parse([{'id': i, 'label': int(y)} for i, y in zip(test.ids, test.labels)])
        row = {'all': evaluate(val, test, evaluator), 'synthetic_threshold': thresholds[name]}
        for condition in ('regular', 'shift'):
            keep = conditions == condition
            if np.any(keep):
                row[condition] = evaluate(val, subset(test, keep), evaluator)
        counts = np.zeros(4, dtype=np.int64)
        for raw, mask in zip(test.native_maps(0.), test.masks()):
            pred = raw > thresholds[name]
            counts += (np.sum(pred & mask), np.sum(pred & ~mask), np.sum(~pred & mask), np.sum(~pred & ~mask))
        tp, fp, fn, tn = (int(v) for v in counts)
        row['synthetic_policy'] = {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                                   'segf1': 2 * tp / max(1, 2 * tp + fp + fn)}
        row['object_folds'] = {}
        for fold in (0, 1, 2):
            identities = {i for obj in payload['outer'] if obj['fold'] == fold for i in obj['images']}
            keep = np.array([i in identities for i in test.ids])
            row['object_folds'][str(fold)] = image_metrics(val, subset(test, keep), evaluator)
        rows[name] = row
        print(json.dumps({'head': name, 'aupro': row['all']['aupro_005'], 'segf1': row['all']['segf1_3sigma']}), flush=True)
    result = {'status': 'completed', 'stage': 'M04a', 'category': category, 'cache_key': key,
              'rows': rows, 'heads': artifact['heads'], 'seconds': time.perf_counter() - start,
              'accuracy_improvement_established': False, 'production_promotion': False,
              'limitations': ['one development category, seed 0', 'matched retrained A10 control; not historical v6 head',
                              'four-category screening, additional seeds and new confirmation remain required']}
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    return result
