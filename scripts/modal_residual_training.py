"""Compressed INP prototype reconstruction and a paired residual mask-head pilot."""

from __future__ import annotations

import importlib.util
import json
import time
from functools import lru_cache
from pathlib import Path

from modal_head_common import fingerprint, head_holdout, require_head_group


def train(cache: Path, payload: dict, output: Path, *, device='cuda'):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch import nn

    from inspector.evaluate import EvalConfig, SplitPredictions, evaluate
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    started = time.perf_counter()
    cfg, cat = payload['contract'], payload['category']
    rc, hc = cfg['reconstruction'], cfg['heads']
    seed_everything(cfg['seed'])
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.use_deterministic_algorithms(True)
    upstream_path = '/references/isvl/models/vision_transformer.py'
    if payload.get('upstream_model_sha256') and hash_file(upstream_path) != payload['upstream_model_sha256']:
        raise ValueError('pinned ISVL module changed')
    spec = importlib.util.spec_from_file_location('isvl_pinned_vit', upstream_path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    prepared = json.loads((cache / 'complete.json').read_text())
    if prepared['cache_key'] != payload['cache_key']:
        raise ValueError('residual feature-cache identity mismatch')
    if not all(hash_file(cache / name) == sha for name, sha in prepared['files'].items()):
        raise ValueError('residual feature-cache checksum mismatch')
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for group in ('head', 'synthetic'):
        require_head_group(group)
        for path in sorted((cache / group).glob('*.npz')):
            with np.load(path, allow_pickle=False) as z:
                identity = str(z['id'])
                if identity not in prepared['selected_ids'] or str(z['group']) != group:
                    raise ValueError('optimizer input is not a selected training-normal derivative')
            records.append({'id': identity, 'group': group, 'path': path})
    held = head_holdout(prepared['selected_ids'], cat, cfg['holdout_fraction'])
    normal_train = [i for i, r in enumerate(records) if r['group'] == 'head' and r['id'] not in held]
    normal_val = [i for i, r in enumerate(records) if r['group'] == 'head' and r['id'] in held]
    head_train = [i for i, r in enumerate(records) if r['id'] not in held]
    head_val = [i for i, r in enumerate(records) if r['id'] in held]
    if not all((normal_train, normal_val, head_train, head_val)):
        raise ValueError('empty original-image-isolated training/holdout partition')

    @lru_cache(maxsize=512)
    def arrays(i):
        with np.load(records[i]['path'], allow_pickle=False) as z:
            feat = z['feat'].astype(np.float32)
            mask = z['mask'].astype(np.float32)
        return feat, mask

    samples = []
    for i in normal_train:
        feat, _ = arrays(i)
        flat = feat.reshape(4, rc['dimensions'], -1)
        positions = np.linspace(0, flat.shape[-1] - 1, rc['statistics_tokens_per_image'], dtype=int)
        samples.append(flat[:, :, positions])
    statistics = np.concatenate(samples, axis=2)
    mean = statistics.mean(2, dtype=np.float64).astype(np.float32)
    std = np.maximum(statistics.std(2, dtype=np.float64), 1e-4).astype(np.float32)
    del samples, statistics

    def draw(indices, tag, count, positive=False):
        rng = np.random.default_rng(int(fingerprint({'seed': cfg['seed'], 'category': cat, 'tag': tag})[:16], 16))
        features, targets = [], []
        size = rc['crop_tokens']
        for _ in range(count):
            feat, mask = arrays(indices[int(rng.integers(len(indices)))])
            h, w = feat.shape[-2:]
            if positive and mask.any() and rng.random() < hc['positive_center_probability']:
                index = int(rng.choice(np.flatnonzero(mask)))
                cy, cx = divmod(index, mask.shape[1])
                cy, cx = cy // 4, cx // 4
            else:
                cy, cx = int(rng.integers(h)), int(rng.integers(w))
            y = min(max(0, cy - size // 2), max(0, h - size))
            x = min(max(0, cx - size // 2), max(0, w - size))
            crop = feat[:, :, y:y + size, x:x + size]
            crop = np.pad(crop, ((0, 0), (0, 0), (0, size - crop.shape[-2]), (0, size - crop.shape[-1])), mode='edge')
            target = mask[4 * y:4 * (y + size), 4 * x:4 * (x + size)]
            target = np.pad(target, ((0, 4 * size - target.shape[0]), (0, 4 * size - target.shape[1])))
            features.append((crop - mean[:, :, None, None]) / std[:, :, None, None])
            targets.append(target)
        return torch.from_numpy(np.stack(features)).to(device), torch.from_numpy(np.stack(targets)[:, None]).to(device)

    class Reconstruction(nn.Module):
        def __init__(self):
            super().__init__()
            dim = rc['dimensions']
            self.queries = nn.Parameter(torch.randn(rc['prototypes'], dim) * .02)
            self.aggregate = upstream.Aggregation_Block(dim, rc['attention_heads'])
            self.bottleneck = upstream.Mlp(dim, dim * 4, drop=rc['bottleneck_dropout'])
            self.decoder = nn.ModuleList([upstream.Prototype_Block(dim, rc['attention_heads'])
                                         for _ in range(rc['decoder_blocks'])])

        def forward(self, feat):
            b, _layers, dim, h, w = feat.shape
            fused = feat.mean(1).flatten(2).transpose(1, 2)
            prototype = self.aggregate(self.queries[None].expand(b, -1, -1), fused)
            coherence = (1 - F.cosine_similarity(fused[:, :, None], prototype[:, None], dim=-1)).amin(-1).mean()
            x = self.bottleneck(fused)
            decoded = []
            for block in self.decoder:
                x = block(x, prototype)
                decoded.append(x.transpose(1, 2).reshape(b, dim, h, w))
            en = [feat[:, :2].mean(1), feat[:, 2:].mean(1)]
            de = list(reversed(decoded))
            return en, de, coherence

    recon = Reconstruction().to(device)
    optimizer = torch.optim.AdamW(recon.parameters(), lr=rc['lr'], weight_decay=rc['weight_decay'])
    validation_features, _ = draw(normal_val, 'normal-holdout', hc['validation_crops'])
    curves, best = [], {'loss': float('inf')}

    def reconstruction_loss(feat):
        en, de, coherence = recon(feat)
        loss = sum((1 - F.cosine_similarity(e, d, dim=1)).mean() for e, d in zip(en, de)) / len(en)
        return loss + rc['coherence_weight'] * coherence

    for step in range(rc['steps'] + 1):
        if step:
            recon.train()
            feat, _ = draw(normal_train, f'normal-step-{step}', rc['batch_size'])
            optimizer.zero_grad()
            loss = reconstruction_loss(feat)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite normal reconstruction loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(recon.parameters(), 1.)
            optimizer.step()
        if step % hc['validation_every'] == 0:
            recon.eval()
            with torch.inference_mode():
                value = float(torch.stack([reconstruction_loss(batch) for batch in validation_features.split(rc['batch_size'])]).mean())
            curves.append({'step': step, 'normal_holdout_loss': value})
            if value < best['loss']:
                best = {'loss': value, 'step': step, 'state': {k: v.detach().cpu().clone() for k, v in recon.state_dict().items()}}
            print(json.dumps(curves[-1]), flush=True)
    recon.load_state_dict(best['state'])
    recon.eval().requires_grad_(False)

    def residual(feat):
        with torch.no_grad():
            en, de, _ = recon(feat)
            abs_maps = [(e - d).abs() for e, d in zip(en, de)]
            cosine = [(1 - F.cosine_similarity(e, d, dim=1))[:, None] for e, d in zip(en, de)]
            full = torch.cat([*abs_maps, *cosine], dim=1)
            scalar = torch.cat([*(a.mean(1, keepdim=True) for a in abs_maps), *cosine], dim=1)
            return {'residual_lr': scalar, 'residual_cnn': full}

    feature_stats, target_stats = draw(head_train, 'head-statistics', hc['statistics_crops'], positive=True)
    got = residual(feature_stats)
    centers = {name: values.mean((0, 2, 3), keepdim=True) for name, values in got.items()}
    spreads = {name: values.std((0, 2, 3), keepdim=True).clamp_min(1e-4) for name, values in got.items()}
    positives = float(target_stats.sum())
    if positives <= 0:
        raise ValueError('synthetic crops contain no positive labels')
    positive_weight = min(10., (target_stats.numel() - positives) / positives)
    del feature_stats, target_stats, got
    nets = {}
    torch.manual_seed(cfg['seed'])
    nets['residual_lr'] = nn.Conv2d(4, 1, 1).to(device)
    torch.manual_seed(cfg['seed'])
    nets['residual_cnn'] = nn.Sequential(nn.Conv2d(258, 64, 1), nn.GroupNorm(8, 64), nn.ReLU(),
        nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(), nn.Conv2d(32, 1, 1)).to(device)
    optimizers = {name: torch.optim.AdamW(net.parameters(), lr=hc['lr'][name], weight_decay=rc['weight_decay']) for name, net in nets.items()}
    best_heads = {name: {'loss': float('inf')} for name in nets}
    head_curves = []
    vf, vy = draw(head_val, 'synthetic-holdout', hc['validation_crops'], positive=True)
    vx = residual(vf)

    def logits(net, name, values):
        return F.interpolate(net((values - centers[name]) / spreads[name]), scale_factor=4, mode='bilinear', align_corners=False)

    def head_loss(prediction, target):
        bce = F.binary_cross_entropy_with_logits(prediction, target, pos_weight=prediction.new_tensor(positive_weight))
        prob = prediction.sigmoid()
        dice = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
        return bce + dice

    for step in range(hc['steps'] + 1):
        if step:
            feat, y = draw(head_train, f'head-step-{step}', hc['batch_size'], positive=True)
            data = residual(feat)
            for name, net in nets.items():
                net.train()
                optimizers[name].zero_grad()
                loss = head_loss(logits(net, name, data[name]), y)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite residual mask-head loss')
                loss.backward()
                optimizers[name].step()
        if step % hc['validation_every'] == 0:
            row = {'step': step}
            for name, net in nets.items():
                net.eval()
                with torch.inference_mode():
                    value = float(torch.stack([head_loss(logits(net, name, vx[name][i:i + hc['batch_size']]), vy[i:i + hc['batch_size']])
                                              for i in range(0, len(vy), hc['batch_size'])]).mean())
                row[name] = value
                if value < best_heads[name]['loss']:
                    best_heads[name] = {'loss': value, 'step': step, 'state': {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
            head_curves.append(row)
            print(json.dumps(row), flush=True)
    thresholds, heads = {}, {}
    for name, net in nets.items():
        net.load_state_dict(best_heads[name]['state'])
        net.eval()
        with torch.inference_mode():
            probabilities = torch.cat([logits(net, name, vx[name][i:i + hc['batch_size']]).sigmoid().flatten()
                                       for i in range(0, len(vy), hc['batch_size'])]).cpu().numpy()
        labels = vy.flatten().bool().cpu().numpy()
        choices = []
        for tau in np.linspace(0, 1, 101):
            pred = probabilities > tau
            tp, fp, fn = np.sum(pred & labels), np.sum(pred & ~labels), np.sum(~pred & labels)
            choices.append(2 * tp / max(1, 2 * tp + fp + fn))
        thresholds[name] = float(np.linspace(0, 1, 101)[int(np.argmax(choices))])
        path = output / f'{name}-weights.npz'
        np.savez(path, **{k: v.numpy() for k, v in best_heads[name]['state'].items()})
        heads[name] = {'step': best_heads[name]['step'], 'synthetic_holdout_loss': best_heads[name]['loss'],
                       'threshold': thresholds[name], 'weight_sha256': hash_file(path), 'parameters': sum(p.numel() for p in net.parameters())}
    np.savez(output / 'reconstruction-weights.npz', **{k: v.numpy() for k, v in best['state'].items()})
    artifact = {'category': cat, 'cache_key': payload['cache_key'], 'contract': cfg,
        'training_ids': sorted({records[i]['id'] for i in head_train}), 'holdout_ids': sorted(held),
        'normalization_mean': mean.tolist(), 'normalization_std': std.tolist(),
        'reconstruction': {'step': best['step'], 'normal_holdout_loss': best['loss'],
            'parameters': sum(p.numel() for p in recon.parameters()), 'weight_sha256': hash_file(output / 'reconstruction-weights.npz')},
        'residual_centers': {k: v.flatten().cpu().tolist() for k, v in centers.items()},
        'residual_spreads': {k: v.flatten().cpu().tolist() for k, v in spreads.items()},
        'heads': heads, 'reconstruction_curve': curves, 'head_curves': head_curves,
        'training_code_sha256': hash_file(__file__)}
    (output / 'trained-heads.json').write_text(json.dumps(artifact, indent=2))
    arrays.cache_clear()
    # All fitted parameters, checkpoint selection and thresholds are saved before opening test features.
    predictions = {name: {} for name in nets}
    data_root = Path(payload['data_root'])
    for split in ('validation', 'test_public'):
        metadata, maps = [], {name: [] for name in nets}
        for path in sorted((cache / split).glob('*.npz')):
            with np.load(path, allow_pickle=False) as z:
                feat = (z['feat'].astype(np.float32) - mean[:, :, None, None]) / std[:, :, None, None]
                metadata.append({'id': str(z['id']), 'label': int(z['label']), 'native': tuple(int(v) for v in z['native']), 'mask': str(z['mask_path'])})
            values = residual(torch.from_numpy(feat[None]).to(device))
            for name, net in nets.items():
                with torch.inference_mode():
                    maps[name].append(logits(net, name, values[name])[0, 0].sigmoid().cpu().numpy())
        order = sorted(range(len(metadata)), key=lambda i: metadata[i]['id'])
        for name in nets:
            meta = [metadata[i] for i in order]
            raw_maps = [maps[name][i] for i in order]
            prediction = SplitPredictions(split=split, ids=[r['id'] for r in meta], labels=np.array([r['label'] for r in meta]),
                defect_types=[''] * len(meta), scores=np.array([float(m.max()) for m in raw_maps]), raw_maps=raw_maps,
                input_sizes=[r['native'] for r in meta], native_sizes=[r['native'] for r in meta],
                mask_paths=[str(data_root / r['mask']) if r['mask'] else None for r in meta])
            prediction.save(output / name, relative_to=data_root)
            predictions[name][split] = SplitPredictions.load(output / name, split, root=data_root)
    rows = {}
    for name in nets:
        val, test = predictions[name]['validation'], predictions[name]['test_public']
        row = {'all': evaluate(val, test, EvalConfig(smoothing_sigma=0., report_oracle=False)), 'threshold': thresholds[name]}
        for subset in ('regular', 'shift'):
            indices = [i for i, identity in enumerate(test.ids) if identity.endswith('_regular.png') == (subset == 'regular')]
            if indices:
                selected = SplitPredictions(split=test.split, ids=[test.ids[i] for i in indices], labels=test.labels[indices],
                    defect_types=[test.defect_types[i] for i in indices], scores=test.scores[indices],
                    raw_maps=[test.raw_maps[i] for i in indices], input_sizes=[test.input_sizes[i] for i in indices],
                    native_sizes=[test.native_sizes[i] for i in indices], mask_paths=[test.mask_paths[i] for i in indices])
                row[subset] = evaluate(val, selected, EvalConfig(smoothing_sigma=0., report_oracle=False))
        counts = {s: np.zeros(7, dtype=np.int64) for s in ('all', 'regular', 'shift')}
        for i, (native, truth) in enumerate(zip(test.native_maps(0.), test.masks())):
            mask = native > thresholds[name]
            reject, label = bool(mask.any()), bool(test.labels[i])
            px = (np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth))
            im = (reject and label, reject and not label, not reject and label, not reject and not label)
            for subset in ('all', 'regular' if test.ids[i].endswith('_regular.png') else 'shift'):
                counts[subset] += (*px, *im)
        row['primary_mask'] = {}
        for subset, count in counts.items():
            tp, fp, fn, itp, ifp, ifn, itn = (int(v) for v in count)
            row['primary_mask'][subset] = {'segf1': 2 * tp / max(1, 2 * tp + fp + fn),
                'classf1': 2 * itp / max(1, 2 * itp + ifp + ifn), 'normal_image_fpr': ifp / max(1, ifp + itn),
                'pixel_counts': [tp, fp, fn], 'image_counts': [itp, ifp, ifn, itn]}
        rows[name] = row
    result = {'status': 'completed', 'stage': cfg['stage'], 'category': cat, 'cache_key': payload['cache_key'],
              'rows': rows, 'heads': heads, 'reconstruction': artifact['reconstruction'], 'seconds': time.perf_counter() - started,
              'training_code_sha256': hash_file(__file__), 'promotion': False,
              'limitations': ['96 selected normal originals per category; one seed', 'fixed 128-dimensional random projections and compressed two-block INP; not full ISVL++', 'unchanged stable-v2 synthetic generator', 'native CNN branch is not included in this pilot']}
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    return result
