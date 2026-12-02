"""Durable account-2 compressed-feature INP/residual-head experiment."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import normal_selection, reserve_call
from modal_round2_reference import image

app = modal.App('mvi-round2-residual-pilot', image=image)
ROOT = baseline.REPO / 'reports/studies/modal/round2'
LAUNCH = ROOT / 'residual-launch.json'


@app.function(cpu=4, memory=16384, timeout=1200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare_data(payload, directory):
    from huggingface_hub import hf_hub_download
    from modal_public_data import RangeReader, extract_public, public_files

    from inspector.data import load_category
    from inspector.utils.hashing import hash_file, hash_object

    os.chdir('/workspace')
    start = time.perf_counter()
    checkpoint = payload['checkpoint']
    path = hf_hub_download('timm/vit_huge_plus_patch16_dinov3.lvd1689m', 'model.safetensors',
                           revision=checkpoint['revision'])
    if hash_file(path) != checkpoint['sha256']:
        raise ValueError('account 2 checkpoint differs from the M01 pin')
    # A commit-addressed download does not create refs/main for timm's offline loader.
    reference = Path(path).parents[2] / 'refs/main'
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(checkpoint['revision'])
    rows = {}
    for cat in payload['contract']['categories']:
        manifest = payload['manifests'][cat]
        if hash_object({k: v for k, v in manifest.items() if k != 'manifest_hash'}) != manifest['manifest_hash']:
            raise ValueError('public data manifest changed')
        base = Path('/data/round2-residual') / cat
        data_root = base / 'data'
        wanted = public_files(manifest)
        if any(not (data_root / name).is_file() or hash_file(data_root / name) != sha for name, sha in wanted.items()):
            with RangeReader(manifest['source_archive']['url']) as stream:
                extract_public(stream, data_root, wanted,
                               lambda n, category=cat: print(f'{category}: verified {n} public files', flush=True))
        idx = load_category(data_root, cat, layout='mvtec_ad2')
        if any(sample.label != 0 for sample in idx['train']):
            raise ValueError('anomalous sample in normal training split')
        actual = {split: idx[split].manifest()['manifest_sha256'] for split in ('train', 'validation', 'test_public')}
        if actual != manifest['content_manifests']:
            raise ValueError('account 2 data differs from the frozen public control')
        rows[cat] = {'data_root': str(data_root), 'content_manifests': actual,
                     'counts': {split: len(idx[split]) for split in ('train', 'validation', 'test_public')}}
        baseline.write_json(base / 'manifest.json', manifest)
    baseline.data.commit()
    from modal_pilot import cache
    cache.commit()
    row = {'status': 'prepared', 'categories': rows, 'checkpoint_sha256': checkpoint['sha256'], 'seconds': time.perf_counter() - start}
    baseline.write_json(Path(directory) / 'prepared.json', row)
    baseline.results.commit()
    return row


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1800, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def extract_features(cat, payload, directory):
    import cv2
    import numpy as np
    import torch

    from inspector.data import load_category
    from inspector.data.synthetic_defects import synthetic_defect, synthetic_rng
    from inspector.data.transforms import load_image
    from inspector.models.tiled_knn import TiledKNN
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    os.chdir('/workspace')
    start = time.perf_counter()
    seed_everything(payload['contract']['seed'])
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    cfg = payload['contract']['features']
    data_root = Path('/data/round2-residual') / cat / 'data'
    idx = load_category(data_root, cat, layout='mvtec_ad2')
    ids = [s.rel_id(idx['train'].root) for s in idx['train']]
    selected = normal_selection(ids, cat, payload['contract']['seed'], payload['contract']['normal_images'])
    key = fingerprint({'run': payload['run_id'], 'category': cat, 'selected_ids': selected})
    folder = Path(directory) / cat / 'features'
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'complete.json'
    if marker.exists():
        old = json.loads(marker.read_text())
        if old['cache_key'] != key or not all(hash_file(folder / p) == sha for p, sha in old['files'].items()):
            raise ValueError('completed residual feature cache changed')
        return {**old, 'reused': True, 'seconds': time.perf_counter() - start}
    model = TiledKNN(backbone='vit_huge_plus_patch16_dinov3', weights='lvd1689m', layers=tuple(cfg['layers']),
        scale=cfg['scale'], tile=cfg['tile'], overlap=cfg['overlap'], tile_batch=cfg['tile_batch'], compute=cfg['compute'], device='cuda')
    rng = np.random.default_rng(cfg['projection_seed'])
    shared = cfg['projection'].startswith('one shared')
    projection = (rng.standard_normal((1 if shared else 4, 1280, cfg['projection_dimensions'])).astype(np.float32)
                  / np.sqrt(cfg['projection_dimensions'])).astype(np.float32)
    if shared:
        projection = np.repeat(projection, 4, axis=0)
    projection_sha = hashlib.sha256(projection.tobytes()).hexdigest()
    projectors = torch.from_numpy(projection).cuda()

    def save(sample, image_, group, variant=-1, mask=None):
        identity = sample.rel_id(idx['train'].root)
        path = folder / group / (fingerprint({'id': identity, 'variant': variant})[:24] + '.npz')
        if verified(path, key):
            return
        preprocessed = model.transform.normalize_image(image_)
        grids = model._grid(preprocessed)
        features = torch.stack([torch.einsum('chw,cd->dhw', grid.float(), projectors[i]) for i, grid in enumerate(grids)])
        if not torch.isfinite(features).all() or features.abs().max() > 60000:
            raise ValueError('projected feature overflow before float16 storage')
        h, w = features.shape[-2:]
        small_mask = (cv2.resize(mask.astype(np.float32), (4 * w, 4 * h), interpolation=cv2.INTER_AREA) > 0
                      if mask is not None else np.zeros((4 * h, 4 * w), bool))
        save_npz(path, {'feat': features.cpu().numpy().astype(np.float16), 'mask': small_mask,
            'id': np.array(identity), 'group': np.array(group), 'variant': np.array(variant),
            'label': np.array(sample.label), 'native': np.array([image_.shape[1], image_.shape[0]]),
            'mask_path': np.array(sample.mask_path.relative_to(data_root).as_posix() if sample.mask_path else '')}, key)

    for n, sample in enumerate(s for s in idx['train'] if s.rel_id(idx['train'].root) in set(selected)):
        identity = sample.rel_id(idx['train'].root)
        image_ = load_image(sample.image_path)
        save(sample, image_, 'head')
        for variant in range(cfg['variants']):
            generated, mask = synthetic_defect(image_, synthetic_rng(payload['contract']['seed'], cat, identity, variant))
            save(sample, generated, 'synthetic', variant, mask)
        if n % 10 == 0:
            baseline.results.commit()
            print(f'{cat}: cached {n + 1}/{len(selected)} training originals and derivatives', flush=True)
    for split in ('validation', 'test_public'):
        for n, sample in enumerate(idx[split]):
            save(sample, load_image(sample.image_path), split)
            if n % 40 == 0:
                print(f'{cat}/{split}: {n + 1}/{len(idx[split])}', flush=True)
        baseline.results.commit()
    files = {p.relative_to(folder).as_posix(): hash_file(p) for p in folder.glob('*/*.npz')}
    row = {'status': 'completed', 'category': cat, 'cache_key': key, 'selected_ids': selected,
           'projection_sha256': projection_sha, 'files': files, 'seconds': time.perf_counter() - start,
           'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20, 'device': torch.cuda.get_device_name()}
    baseline.write_json(marker, row)
    baseline.results.commit()
    return row


@app.function(gpu='A10', cpu=4, memory=32768, timeout=900, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def train_heads(cat, payload, directory, feature_receipt):
    import modal_residual_training

    os.chdir('/workspace')
    job = {'contract': payload['contract'], 'category': cat, 'cache_key': feature_receipt['cache_key'],
           'data_root': str(Path('/data/round2-residual') / cat / 'data'),
           'upstream_model_sha256': payload['upstream_model_sha256']}
    result = modal_residual_training.train(Path(directory) / cat / 'features', job, Path(directory) / cat / 'trained')
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=180, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def runtime_smoke(payload):
    import copy

    import numpy as np
    from modal_residual_training import train
    from PIL import Image

    from inspector.utils.hashing import hash_file

    started = time.perf_counter()
    cfg = copy.deepcopy(payload['contract'])
    cfg['stage'] = 'artificial-runtime-fixture'
    cfg['reconstruction'].update(steps=2, batch_size=2, crop_tokens=4, statistics_tokens_per_image=8)
    cfg['heads'].update(steps=2, batch_size=2, validation_every=1, validation_crops=4, statistics_crops=8)
    folder = Path('/results/round2-residual-smoke')
    cache = folder / 'features'
    data_root = Path('/data/round2-residual-fixture')
    ids = [f'fixture/train/good/{i}.png' for i in range(8)]
    rng = np.random.default_rng(0)
    base = rng.normal(size=(4, 128, 8, 8)).astype(np.float16)

    def save(identity, group, positive=False, label=0):
        feat = base.copy()
        mask = np.zeros((32, 32), bool)
        mask_path = ''
        if positive:
            feat[:, :, 2:6, 2:6] += 3
            mask[8:24, 8:24] = True
            mask_path = 'fixture/mask.png'
        path = cache / group / (fingerprint({'id': identity})[:24] + '.npz')
        save_npz(path, {'feat': feat, 'mask': mask, 'id': np.array(identity), 'group': np.array(group),
            'label': np.array(label), 'native': np.array([64, 64]), 'mask_path': np.array(mask_path)}, 'runtime-fixture')

    for identity in ids:
        save(identity, 'head')
        save(identity, 'synthetic', True)
    for i in range(4):
        save(f'fixture/validation/good/{i}_regular.png', 'validation')
    for label in (0, 1):
        for i in range(3):
            for condition in ('regular', 'shift_1'):
                save(f'fixture/test_public/{label}/{i}_{condition}.png', 'test_public', bool(label), label)
    target = data_root / 'fixture/mask.png'
    target.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((64, 64), np.uint8)
    mask[16:48, 16:48] = 255
    Image.fromarray(mask).save(target)
    baseline.write_json(cache / 'complete.json', {'cache_key': 'runtime-fixture', 'selected_ids': ids,
        'files': {p.relative_to(cache).as_posix(): hash_file(p) for p in cache.glob('*/*.npz')}})
    result = train(cache, {'contract': cfg, 'category': 'fixture', 'cache_key': 'runtime-fixture', 'data_root': str(data_root)}, folder / 'trained', device='cpu')
    row = {'status': 'completed', 'seconds': time.perf_counter() - started, 'role': 'artificial features, no accuracy evidence',
           'head_count': len(result['heads']), 'checkpoints_before_test': (folder / 'trained/trained-heads.json').exists()}
    baseline.write_json(folder / 'smoke.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=256, timeout=8100, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / 'ledger.jsonl'
    status = {'status': 'running', 'phase': 'runtime-smoke', 'production_promotion': False}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()

    def run(name, function, args, seconds, hourly):
        saved = folder / f'{name}.json'
        status['phase'] = name
        if saved.exists():
            return json.loads(saved.read_text())
        reserve_call(ledger, account=2, action=name, hourly=hourly, seconds=seconds, cap=payload['contract']['budget']['total_usd'])
        persist()
        result = function.remote(*args)
        baseline.write_json(saved, result)
        persist()
        return result

    try:
        reserve_call(ledger, account=2, action='residual-controller', hourly=rates['controller'], seconds=8100, cap=payload['contract']['budget']['total_usd'])
        persist()
        run('runtime-smoke', runtime_smoke, (payload,), 180, rates['cpu'])
        run('prepare', prepare_data, (payload, directory), 1200, rates['cpu'])
        for cat in payload['contract']['categories']:
            receipt = run(cat + '-features', extract_features, (cat, payload, directory), 1800, rates['gpu'])
            run(cat + '-training', train_heads, (cat, payload, directory, receipt), 900, rates['gpu'])
        status.update(status='completed', phase='residual_pilot_results')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1600])
    persist()
    return status


@app.local_entrypoint()
def main(protocol_file: str = 'residual-lite-pilot-v1.json'):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '2':
        raise ValueError('R2 uses account 2 with explicit independent reservations')
    if protocol_file not in ('residual-lite-pilot-v1.json', 'residual-lite-shared-pilot-v1.json'):
        raise ValueError('only the two declared compression protocols are allowed')
    shared = 'shared' in protocol_file
    contract = json.loads((baseline.REPO / 'configs/experiments/modal' / protocol_file).read_text())
    if shared:
        ledger = baseline.REPO / 'artifacts/modal/round2-residual-ledger.jsonl'
        prior = sum(json.loads(line)['reserved_usd'] for line in ledger.read_text().splitlines())
        if prior + contract['budget']['total_usd'] > contract['budget']['family_total_usd']:
            raise ValueError('combined two-configuration pilot reservation cap would be exceeded')
    weights = json.loads((baseline.REPO / 'reports/studies/modal/preparation.json').read_text())['checkpoint_sha256']
    relative = next(k for k in weights if k.endswith('model.safetensors'))
    source = Path(__file__).read_bytes() + (baseline.REPO / 'scripts/modal_residual_training.py').read_bytes()
    payload = {'contract': contract, 'checkpoint': {'sha256': weights[relative], 'revision': relative.split('/snapshots/')[1].split('/')[0]},
        'manifests': {cat: json.loads((baseline.REPO / 'artifacts/modal/baseline' / f'{cat}.json').read_text()) for cat in contract['categories']},
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'upstream_model_sha256': hashlib.sha256((baseline.REPO / 'artifacts/research/round2/isvl/models/vision_transformer.py').read_bytes()).hexdigest()}
    payload['run_id'] = fingerprint(payload)[:20]
    workspace = modal.Workspace.from_context()
    if float(workspace.billing.summary().metered_cost) + contract['budget']['total_usd'] > 25:
        raise ValueError('account 2 main budget would be exceeded')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .25 * mem}
    directory = '/results/round2-residual/' + payload['run_id']
    call = pipeline.spawn(payload, directory, rates)
    launch_path = ROOT / 'residual-shared-launch.json' if shared else LAUNCH
    baseline.write_json(launch_path, {'remote_directory': directory.removeprefix('/results'), 'function_call_id': call.object_id,
                        'contract': contract, 'run_id': payload['run_id'], 'rates': rates, 'source_sha256': payload['source_sha256']})
    print(json.dumps({'directory': directory, 'call_id': call.object_id, 'cap_usd': 6.0}))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=('independent', 'shared'), default='independent')
    shared = parser.parse_args().variant == 'shared'
    launch = json.loads((ROOT / 'residual-shared-launch.json' if shared else LAUNCH).read_text())
    target = ROOT / ('residual-shared' if shared else 'residual')
    directory = launch['remote_directory']
    completed_categories = set()
    for name in ('status', 'runtime-smoke', 'prepare', 'fruit_jelly-features', 'fruit_jelly-training', 'vial-features', 'vial-training'):
        try:
            raw = b''.join(baseline.results.read_file(directory + '/' + name + '.json'))
        except FileNotFoundError:
            continue
        baseline.write_json(target / f'{name}.json', json.loads(raw))
        if name.endswith('-training'):
            completed_categories.add(name.removesuffix('-training'))
    for cat in launch['contract']['categories']:
        # The training process writes this large artifact before test inference finishes.
        # Only collect after the controller publishes its atomic completion receipt.
        if cat not in completed_categories:
            continue
        try:
            raw = b''.join(baseline.results.read_file(directory + '/' + cat + '/trained/trained-heads.json'))
        except FileNotFoundError:
            continue
        baseline.write_json(target / f'{cat}-trained-heads.json', json.loads(raw))
    raw = b''.join(baseline.results.read_file(directory + '/ledger.jsonl'))
    ledger_name = 'round2-residual-shared-ledger.jsonl' if shared else 'round2-residual-ledger.jsonl'
    (baseline.REPO / 'artifacts/modal' / ledger_name).write_bytes(raw)
    print((target / 'status.json').read_text())
