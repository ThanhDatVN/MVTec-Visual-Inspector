"""Replay frozen lite-INP weights, then match inference context to training crops."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import axis_windows, reserve_call
from modal_round2_reference import image

app = modal.App('mvi-round2-context-audit', image=image)
ROOT = baseline.REPO / 'reports/studies/modal/round2'
LAUNCH = ROOT / 'context-audit-launch.json'


@app.function(gpu='A10', cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def evaluate_context(variant, cat, payload, directory):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch import nn

    from inspector.evaluate import EvalConfig, SplitPredictions, evaluate
    from inspector.utils.hashing import hash_file

    os.chdir('/workspace')
    started = time.perf_counter()
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    source = Path('/results' + payload['sources'][variant]) / cat
    artifact = json.loads((source / 'trained/trained-heads.json').read_text())
    rc = artifact['contract']['reconstruction']
    spec = importlib.util.spec_from_file_location('isvl_pinned_vit', '/references/isvl/models/vision_transformer.py')
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)

    class Reconstruction(nn.Module):
        def __init__(self):
            super().__init__()
            dim = rc['dimensions']
            self.queries = nn.Parameter(torch.zeros(rc['prototypes'], dim))
            self.aggregate = upstream.Aggregation_Block(dim, rc['attention_heads'])
            self.bottleneck = upstream.Mlp(dim, dim * 4, drop=rc['bottleneck_dropout'])
            self.decoder = nn.ModuleList([upstream.Prototype_Block(dim, rc['attention_heads']) for _ in range(rc['decoder_blocks'])])

        def forward(self, feat):
            b, _layers, dim, h, w = feat.shape
            fused = feat.mean(1).flatten(2).transpose(1, 2)
            prototype = self.aggregate(self.queries[None].expand(b, -1, -1), fused)
            x = self.bottleneck(fused)
            decoded = []
            for block in self.decoder:
                x = block(x, prototype)
                decoded.append(x.transpose(1, 2).reshape(b, dim, h, w))
            en = [feat[:, :2].mean(1), feat[:, 2:].mean(1)]
            de = list(reversed(decoded))
            absolute = [(e - d).abs() for e, d in zip(en, de)]
            cosine = [(1 - F.cosine_similarity(e, d, dim=1))[:, None] for e, d in zip(en, de)]
            return {'residual_lr': torch.cat([*(a.mean(1, keepdim=True) for a in absolute), *cosine], dim=1),
                    'residual_cnn': torch.cat([*absolute, *cosine], dim=1)}

    recon = Reconstruction().cuda().eval()
    nets = {'residual_lr': nn.Conv2d(4, 1, 1).cuda(),
        'residual_cnn': nn.Sequential(nn.Conv2d(258, 64, 1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(), nn.Conv2d(32, 1, 1)).cuda()}

    def load(module, filename, expected):
        path = source / 'trained' / filename
        if hash_file(path) != expected:
            raise ValueError('frozen model weight checksum changed')
        with np.load(path, allow_pickle=False) as z:
            module.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
        module.eval().requires_grad_(False)

    load(recon, 'reconstruction-weights.npz', artifact['reconstruction']['weight_sha256'])
    for name, net in nets.items():
        load(net, f'{name}-weights.npz', artifact['heads'][name]['weight_sha256'])
    mean, std = (np.array(artifact[k], dtype=np.float32) for k in ('normalization_mean', 'normalization_std'))
    centers = {k: torch.tensor(v, device='cuda')[None, :, None, None] for k, v in artifact['residual_centers'].items()}
    spreads = {k: torch.tensor(v, device='cuda')[None, :, None, None] for k, v in artifact['residual_spreads'].items()}

    def predict(feat):
        with torch.inference_mode():
            values = recon(torch.from_numpy(feat[None].copy()).cuda())
            return {name: F.interpolate(net((values[name] - centers[name]) / spreads[name]),
                    scale_factor=4, mode='bilinear', align_corners=False)[0, 0].sigmoid().cpu().numpy() for name, net in nets.items()}

    data_root = Path('/data/round2-residual') / cat / 'data'
    path = next(iter(sorted((source / 'features/validation').glob('*.npz'))))
    with np.load(path, allow_pickle=False) as z:
        feat = (z['feat'].astype(np.float32) - mean[:, :, None, None]) / std[:, :, None, None]
        identity = str(z['id'])
    replay = predict(feat)
    errors = {}
    for name, values in replay.items():
        old = SplitPredictions.load(source / 'trained' / name, 'validation', root=data_root)
        expected = old.raw_maps[old.ids.index(identity)]
        errors[name] = {'maximum_absolute_error': float(np.max(np.abs(values.astype(np.float16).astype(np.float32) - expected.astype(np.float32)))),
                        'float16_byte_equal': bool(np.array_equal(values.astype(np.float16), expected))}
    if any(row['maximum_absolute_error'] > .0005 for row in errors.values()):
        raise ValueError('frozen-model replay gate failed; no tiled test evaluation')
    output = Path(directory) / variant / cat
    output.mkdir(parents=True, exist_ok=True)
    baseline.write_json(output / 'replay.json', {'validation_id': identity, 'errors': errors})

    def tiled(feat):
        h, w = feat.shape[-2:]
        result = {name: np.full((4 * h, 4 * w), np.nan, np.float32) for name in nets}
        for ys, ye, ky0, ky1 in axis_windows(h):
            for xs, xe, kx0, kx1 in axis_windows(w):
                crop = feat[:, :, ys:ye, xs:xe]
                crop = np.pad(crop, ((0, 0), (0, 0), (0, 16 - crop.shape[-2]), (0, 16 - crop.shape[-1])), mode='edge')
                values = predict(crop)
                for name, prob in values.items():
                    result[name][4 * ky0:4 * ky1, 4 * kx0:4 * kx1] = prob[4 * (ky0 - ys):4 * (ky1 - ys), 4 * (kx0 - xs):4 * (kx1 - xs)]
        if any(not np.isfinite(m).all() for m in result.values()):
            raise ValueError('tiled inference failed to cover the full grid')
        return result

    predictions = {name: {} for name in nets}
    for split in ('validation', 'test_public'):
        metadata, maps = [], {name: [] for name in nets}
        for path in sorted((source / 'features' / split).glob('*.npz')):
            with np.load(path, allow_pickle=False) as z:
                feat = (z['feat'].astype(np.float32) - mean[:, :, None, None]) / std[:, :, None, None]
                metadata.append({'id': str(z['id']), 'label': int(z['label']), 'native': tuple(int(v) for v in z['native']), 'mask': str(z['mask_path'])})
            values = tiled(feat)
            for name in nets:
                maps[name].append(values[name])
        order = sorted(range(len(metadata)), key=lambda i: metadata[i]['id'])
        for name in nets:
            meta = [metadata[i] for i in order]
            raw = [maps[name][i] for i in order]
            pred = SplitPredictions(split=split, ids=[r['id'] for r in meta], labels=np.array([r['label'] for r in meta]),
                defect_types=[''] * len(meta), scores=np.array([float(m.max()) for m in raw]), raw_maps=raw,
                input_sizes=[r['native'] for r in meta], native_sizes=[r['native'] for r in meta],
                mask_paths=[str(data_root / r['mask']) if r['mask'] else None for r in meta])
            pred.save(output / name, relative_to=data_root)
            predictions[name][split] = SplitPredictions.load(output / name, split, root=data_root)
    rows = {}
    for name in nets:
        val, test = predictions[name]['validation'], predictions[name]['test_public']
        threshold = artifact['heads'][name]['threshold']
        row = {'all': evaluate(val, test, EvalConfig(smoothing_sigma=0., report_oracle=False)), 'threshold': threshold}
        counts = {sub: np.zeros(7, dtype=np.int64) for sub in ('all', 'regular', 'shift')}
        for i, (native, truth) in enumerate(zip(test.native_maps(0.), test.masks())):
            mask = native > threshold
            reject, label = bool(mask.any()), bool(test.labels[i])
            px = (np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth))
            im = (reject and label, reject and not label, not reject and label, not reject and not label)
            for sub in ('all', 'regular' if test.ids[i].endswith('_regular.png') else 'shift'):
                counts[sub] += (*px, *im)
        row['primary_mask'] = {}
        for sub, count in counts.items():
            tp, fp, fn, itp, ifp, ifn, itn = (int(v) for v in count)
            row['primary_mask'][sub] = {'segf1': 2 * tp / max(1, 2 * tp + fp + fn),
                'normal_image_fpr': ifp / max(1, ifp + itn), 'pixel_counts': [tp, fp, fn], 'image_counts': [itp, ifp, ifn, itn]}
        rows[name] = row
    row = {'status': 'completed', 'category': cat, 'variant': variant, 'stage': payload['contract']['stage'],
           'rows': rows, 'replay': errors, 'training_steps': 0, 'seconds': time.perf_counter() - started,
           'source_weight_hashes': {name: artifact['heads'][name]['weight_sha256'] for name in nets}, 'promotion': False}
    baseline.write_json(output / 'result.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=256, timeout=6000, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / 'ledger.jsonl'
    status = {'status': 'running', 'phase': 'await_frozen_models', 'production_promotion': False}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()

    try:
        reserve_call(ledger, account=2, action='context-controller', hourly=rates['controller'], seconds=6000, cap=1.5)
        persist()
        deadline = time.monotonic() + 3000
        while True:
            baseline.results.reload()
            states = [json.loads(Path('/results' + path + '/status.json').read_text()) for path in payload['sources'].values()]
            if any(row['status'] == 'failed' for row in states):
                raise ValueError('source model pipeline failed')
            if all(row['status'] == 'completed' for row in states):
                break
            if time.monotonic() > deadline:
                raise TimeoutError('frozen model batch is not ready')
            time.sleep(15)
        for variant in payload['contract']['variants']:
            for cat in payload['contract']['categories']:
                action = variant + '-' + cat
                reserve_call(ledger, account=2, action=action, hourly=rates['gpu'], seconds=600, cap=1.5)
                status['phase'] = action
                persist()
                result = evaluate_context.remote(variant, cat, payload, directory)
                baseline.write_json(folder / f'{action}.json', result)
                persist()
        status.update(status='completed', phase='context_audit_results')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '2':
        raise ValueError('the frozen residual models are in account 2')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/residual-context-audit-v1.json').read_text())
    sources = {variant: json.loads((ROOT / name).read_text())['remote_directory'] for variant, name in (
        ('independent', 'residual-launch.json'), ('shared', 'residual-shared-launch.json'))}
    payload = {'contract': cfg, 'sources': sources, 'worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    w = modal.Workspace.from_context()
    if float(w.billing.summary().metered_cost) + 1.5 > 25:
        raise ValueError('account main cap would be exceeded')
    live = w.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'gpu': gpu + 4 * cpu + 16 * mem, 'controller': .125 * cpu + .25 * mem}
    directory = '/results/round2-context-audit/' + fingerprint(payload)[:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'function_call_id': call.object_id,
                               'contract': cfg, 'rates': rates})
    print(json.dumps({'directory': directory, 'call_id': call.object_id, 'cap_usd': 1.5}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    names = ['status', *(variant + '-' + cat for variant in launch['contract']['variants'] for cat in launch['contract']['categories'])]
    for name in names:
        try:
            raw = b''.join(baseline.results.read_file(launch['remote_directory'] + '/' + name + '.json'))
        except FileNotFoundError:
            continue
        baseline.write_json(ROOT / 'context-audit' / f'{name}.json', json.loads(raw))
    raw = b''.join(baseline.results.read_file(launch['remote_directory'] + '/ledger.jsonl'))
    (baseline.REPO / 'artifacts/modal/round2-context-audit-ledger.jsonl').write_bytes(raw)
    print((ROOT / 'context-audit/status.json').read_text())
