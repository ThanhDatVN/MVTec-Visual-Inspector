"""Streaming, self-excluding two-fold feature cache for the matched A10 head pilot."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, partition, save_npz, verified

head_image = baseline.image
app = modal.App('mvi-modal-head-cache', image=head_image)
ROOT = baseline.REPO / 'reports/studies/modal'
LAUNCH = ROOT / 'head-cache-launch.json'


def paths(payload):
    from inspector.config import load_config
    from inspector.runner import implementation_id
    from inspector.utils.hashing import hash_file

    identity = {'features': payload['contract']['features'], 'seed': payload['contract']['seed'],
                'category': payload['contract']['category'], 'folds': payload['folds'],
                'data': payload['data'], 'm00_hash': payload['m00_hash'],
                'checkpoints': payload['checkpoints'], 'baseline_identity': payload['baseline_identity'],
                'implementation_id': implementation_id(), 'worker_sha256': hash_file(__file__),
                'helper_sha256': hash_file('/workspace/scripts/modal_head_common.py'),
                'recipes': [load_config(f'configs/recipes/{name}.yaml') for name in (
                    'candidate-v5-component-dinov3hplus', 'candidate-v3-patchcore-1280')]}
    key = fingerprint(identity)
    root = Path('/results/head-cache') / key[:20]
    root.mkdir(parents=True, exist_ok=True)
    return key, root, identity


def finished(marker, key):
    from inspector.utils.hashing import hash_file

    if not marker.exists():
        return None
    row = json.loads(marker.read_text())
    if row['cache_key'] != key or not row['files']:
        raise ValueError('incompatible or empty head cache completion marker')
    if not all((marker.parent / p).is_file() and hash_file(marker.parent / p) == h
               for p, h in row['files'].items()):
        raise ValueError('completed head cache is corrupt')
    return row


def complete(marker, key, row, files):
    from inspector.utils.hashing import hash_file

    row = {**row, 'status': 'completed', 'cache_key': key,
           'files': {p.relative_to(marker.parent).as_posix(): hash_file(p) for p in files}}
    baseline.write_json(marker, row)
    baseline.results.commit()
    return row


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare(payload):
    from inspector.data import load_category
    from inspector.utils.hashing import hash_file

    os.chdir('/workspace')
    start = time.perf_counter()
    cat = payload['contract']['category']
    key, root, identity = paths(payload)
    idx = load_category(f'/data/baseline/{cat}/data', cat, layout='mvtec_ad2')
    actual = {s: idx[s].manifest()['manifest_sha256'] for s in ('train', 'validation', 'test_public')}
    if actual != payload['data'] or any(s.label != 0 for s in idx['train']):
        raise ValueError('head pilot data changed or includes anomalous training inputs')
    ids = [s.rel_id(idx['train'].root) for s in idx['train']]
    for fold in (0, 1):
        partition(ids, payload['folds'], fold)
    if not all(hash_file(Path('/cache') / p) == h for p, h in payload['checkpoints'].items()):
        raise ValueError('backbone checkpoint differs from the M01 pin')
    for relative in payload['checkpoints']:
        if '/snapshots/' in relative:
            repository, snapshot = relative.split('/snapshots/', 1)
            if (Path('/cache') / repository / 'refs/main').read_text().strip() != snapshot.split('/')[0]:
                raise ValueError('offline HF selection differs from the pinned checkpoint revision')
    baseline.write_json(root / 'identity.json', identity)
    row = {'status': 'prepared', 'category': cat, 'cache_key': key, 'directory': str(root),
           'train': len(ids), 'validation': len(idx['validation']), 'test': len(idx['test_public']),
           'seconds': time.perf_counter() - start}
    baseline.write_json(root / 'prepared.json', row)
    baseline.results.commit()
    return row


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1800, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1'},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def cache_fold(payload, fold: int):
    import gc
    import hashlib

    import numpy as np
    import torch
    from ad2_e23_head_features import dino_maps, quarter_mask, wrn_maps
    from modal_bank_checkpoint import restore_fitted_bank, save_fitted_bank

    from inspector.config import deep_merge, load_config
    from inspector.data import load_category
    from inspector.data.core import DatasetIndex
    from inspector.data.synthetic_defects import synthetic_defect, synthetic_rng
    from inspector.data.transforms import load_image
    from inspector.runner import prepare as model_prepare
    from inspector.utils.seed import seed_everything

    os.chdir('/workspace')
    torch.set_num_threads(4)
    start = time.perf_counter()
    cfg = payload['contract']
    cat, seed = cfg['category'], cfg['seed']
    key, root, _ = paths(payload)
    folder = root / f'fold-{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    previous = finished(folder / 'complete.json', key)
    if previous:
        return {**previous, 'reused': True, 'seconds': time.perf_counter() - start}
    data_root = Path('/data/baseline') / cat / 'data'
    idx = load_category(data_root, cat, layout='mvtec_ad2')
    by_id = {s.rel_id(idx['train'].root): s for s in idx['train']}
    fit_ids, held_ids = partition(list(by_id), payload['folds'], fold)
    bank = DatasetIndex([by_id[i] for i in fit_ids], root=idx['train'].root, category=cat,
                        split_name='train', layout=idx['train'].layout)

    def items():
        for identity_ in held_ids:
            image = load_image(by_id[identity_].image_path)
            yield 'head', identity_, -1, image, None
            for variant in range(cfg['features']['variants']):
                defect, mask = synthetic_defect(image, synthetic_rng(seed, cat, identity_, variant,
                                               version=cfg['features']['generator_hash_version']))
                yield 'synthetic', identity_, variant, defect, quarter_mask(mask)
        for sample in idx['validation']:
            yield 'validation', sample.rel_id(idx['validation'].root), -1, load_image(sample.image_path), None

    for method, recipe in (('tiled_knn', 'candidate-v5-component-dinov3hplus'),
                           ('patchcore', 'candidate-v3-patchcore-1280')):
        marker = folder / f'{method}-complete.json'
        if finished(marker, key):
            continue
        seed_everything(seed)
        model_cfg = deep_merge(load_config('configs/data/mvtec_ad2.yaml'), load_config(f'configs/recipes/{recipe}.yaml'))
        _, model, _ = model_prepare(model_cfg, method=method, category=cat, seed=seed,
                                    data_root=data_root, role='development')
        provenance = {'cache_key': key, 'fold': fold, 'method': method, 'fit_ids': fingerprint(fit_ids)}
        checkpoint = folder / 'bank'
        if method == 'tiled_knn' and (checkpoint / 'meta.json').exists():
            restore_fitted_bank(model, checkpoint, expected_provenance=provenance)
        else:
            print(f'{cat}/fold-{fold}/{method}: fit {len(bank)} normals; hold out {len(held_ids)}', flush=True)
            model.fit(bank)
            if method == 'tiled_knn':
                save_fitted_bank(model, checkpoint, provenance=provenance)
                baseline.results.commit()
        count = 0
        for group, identity_, variant, image, mask in items():
            name = fingerprint({'group': group, 'id': identity_, 'variant': variant})[:24] + '.npz'
            intermediate = folder / 'dino' / group / name
            target = intermediate if method == 'tiled_knn' else folder / group / name
            if verified(target, key):
                continue
            pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
            if method == 'tiled_knn':
                arrays = {**dino_maps(model, image), 'id': np.array(identity_), 'variant': np.array(variant),
                          'group': np.array(group), 'native': np.array(image.shape[1::-1]),
                          'pixel_sha256': np.array(pixel_hash)}
                if mask is not None:
                    arrays['mask'] = mask
            else:
                if not verified(intermediate, key):
                    raise ValueError('WRN stage requires a verified DINO shard')
                with np.load(intermediate, allow_pickle=False) as z:
                    arrays = {k: z[k].copy() for k in z.files}
                if str(arrays['pixel_sha256']) != pixel_hash:
                    raise ValueError('synthetic pixels differ between backbone passes')
                arrays.update(wrn_maps(model, image))
            save_npz(target, arrays, key)
            count += 1
            if count % 50 == 0:
                print(f'{cat}/fold-{fold}/{method}: stored {count} shards', flush=True)
                baseline.results.commit()
        files = sorted((folder / 'dino').glob('*/*.npz')) if method == 'tiled_knn' else sorted(
            p for group in ('head', 'synthetic', 'validation') for p in (folder / group).glob('*.npz'))
        complete(marker, key, {'category': cat, 'fold': fold, 'method': method}, files)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    files = sorted(p for group in ('head', 'synthetic', 'validation') for p in (folder / group).glob('*.npz'))
    return complete(folder / 'complete.json', key,
                    {'category': cat, 'fold': fold, 'fit_ids': fit_ids, 'held_ids': held_ids,
                     'seconds': time.perf_counter() - start}, files)


@app.function(gpu='A10', cpu=4, memory=32768, timeout=600, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1'},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def cache_full(payload):
    import numpy as np
    import torch
    from ad2_e23_head_features import dino_maps
    from modal_bank_checkpoint import restore_fitted_bank

    from inspector.config import deep_merge, load_config
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions
    from inspector.runner import prepare as model_prepare
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    os.chdir('/workspace')
    torch.set_num_threads(4)
    start = time.perf_counter()
    cat, seed = payload['contract']['category'], payload['contract']['seed']
    seed_everything(seed)
    key, root, _ = paths(payload)
    folder = root / 'full'
    folder.mkdir(parents=True, exist_ok=True)
    previous = finished(folder / 'complete.json', key)
    if previous:
        return {**previous, 'reused': True, 'seconds': time.perf_counter() - start}
    base, _manifest, identity, original = baseline.remote_paths(cat)
    if identity != payload['baseline_identity']:
        raise ValueError('full-bank A10 control identity changed')
    config = deep_merge(load_config('configs/data/mvtec_ad2.yaml'),
                        load_config('configs/recipes/candidate-v5-component-dinov3hplus.yaml'))
    _, model, idx = model_prepare(config, method='tiled_knn', category=cat, seed=seed,
                                  data_root=base / 'data', role='development')
    provenance = {**identity, 'method': 'tiled_knn', 'category': cat, 'train_manifest': payload['data']['train']}
    restore_fitted_bank(model, original / 'tiled_knn/bank', expected_provenance=provenance)
    scored = json.loads((original / 'scored.json').read_text())
    for split in ('validation', 'test_public'):
        for suffix in ('maps.npz', 'predictions.json'):
            relative = f'patchcore/{split}.{suffix}'
            if hash_file(original / relative) != scored['files'][relative]:
                raise ValueError('full-bank WRN cache checksum differs')
        wrn = SplitPredictions.load(original / 'patchcore', split, root=base / 'data')
        for sample in idx[split]:
            identity_ = sample.rel_id(idx[split].root)
            target = folder / split / (fingerprint({'id': identity_})[:24] + '.npz')
            if verified(target, key):
                continue
            i = wrn.ids.index(identity_)
            image = load_image(sample.image_path)
            arrays = {**dino_maps(model, image), 'wrn': wrn.raw_maps[i].astype(np.float16),
                      'wrn_input': np.array(wrn.input_sizes[i]), 'native': np.array(wrn.native_sizes[i]),
                      'id': np.array(identity_), 'label': np.array(sample.label),
                      'mask_path': np.array(sample.mask_path.relative_to(base / 'data').as_posix()
                                            if sample.mask_path else ''),
                      'mask_path_base': np.array('data_root')}
            save_npz(target, arrays, key)
        print(f'{cat}/full: saved {split} features', flush=True)
    files = sorted(folder.glob('*/*.npz'))
    return complete(folder / 'complete.json', key,
                    {'category': cat, 'seconds': time.perf_counter() - start}, files)


@app.function(cpu=.125, memory=256, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(run_path, payload, rates):
    directory = Path(run_path)
    directory.mkdir(parents=True, exist_ok=True)
    ledger = directory / 'ledger.jsonl'
    if not ledger.exists():
        ledger.touch()
        baseline.reserve(ledger, category='controller', action='head-cache',
                         hourly=.125 * rates['cpu_hour_cost'] + .25 * rates['mem_gib_hour_cost'],
                         seconds=7200, cap=payload['contract']['budget']['cache_usd'])
    status = {'status': 'running', 'phase': 'await_previous_baseline', 'production_promotion': False}

    def persist():
        baseline.write_json(directory / 'status.json', status)
        baseline.results.commit()

    persist()
    try:
        deadline = time.monotonic() + 1800
        while True:
            baseline.results.reload()
            previous = json.loads(Path('/results' + payload['previous_controller'] + '/status.json').read_text())
            if previous['status'] != 'running':
                if previous['status'] != 'baseline_diagnostics_completed' or not previous['wallplugs_numeric_gate']:
                    raise ValueError('previous diagnostic controller did not finish its final control successfully')
                break
            if time.monotonic() > deadline:
                raise TimeoutError('waiting for previous baseline; no head-cache GPU was launched')
            time.sleep(15)
        cpu_rate = 4 * rates['cpu_hour_cost'] + 16 * rates['mem_gib_hour_cost']
        gpu_rate = rates['gpu_hour_cost_a10g'] + 4 * rates['cpu_hour_cost'] + 32 * rates['mem_gib_hour_cost']
        for action, function, args, timeout, hourly in (
            ('prepare', prepare, (payload,), 600, cpu_rate),
            ('fold-0', cache_fold, (payload, 0), 1800, gpu_rate),
            ('fold-1', cache_fold, (payload, 1), 1800, gpu_rate),
            ('full', cache_full, (payload,), 600, gpu_rate),
        ):
            status['phase'] = action
            saved = directory / f'{action}.json'
            if saved.exists():
                record = json.loads(saved.read_text())
            else:
                baseline.reserve(ledger, category=payload['contract']['category'], action=action,
                                 hourly=hourly, seconds=timeout, cap=payload['contract']['budget']['cache_usd'])
                persist()
                record = function.remote(*args)
                baseline.write_json(saved, record)
            if action == 'prepare':
                status.update(cache_key=record['cache_key'], cache_directory=record['directory'])
            persist()
        status.update(status='cache_ready')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('shared-cache pilot is assigned to account 1')
    contract = json.loads((baseline.REPO / 'configs/experiments/modal/matched-head-pilot-v1.json').read_text())
    control = json.loads((ROOT / 'baseline/fruit_jelly-evaluate.json').read_text())
    repeated = json.loads((ROOT / 'diagnostic/rice-refit-check.json').read_text())
    if not control['numeric_gate'] or not repeated['repeatability_gate']:
        raise ValueError('matched-control prerequisites have not passed')
    m00 = json.loads((ROOT / 'object-folds.json').read_text())
    if fingerprint({k: v for k, v in m00.items() if k != 'manifest_hash'}) != m00['manifest_hash']:
        raise ValueError('frozen M00 fold manifest changed')
    category = m00['categories'][contract['category']]
    payload = {'contract': contract, 'folds': category['train_head_folds'], 'data': category['content_manifests'],
               'm00_hash': m00['manifest_hash'], 'baseline_identity': control['identity'],
               'checkpoints': json.loads((ROOT / 'preparation.json').read_text())['checkpoint_sha256'],
               'previous_controller': json.loads((ROOT / 'refit-check-launch.json').read_text())['remote_directory']}
    source = Path(__file__).read_bytes() + (baseline.REPO / 'scripts/modal_head_common.py').read_bytes()
    run_id = fingerprint({'payload': payload, 'source': hashlib.sha256(source).hexdigest()})[:20]
    run_path = f'/results/head-cache-runs/{run_id}'
    workspace = modal.Workspace.from_context()
    if float(workspace.billing.summary().metered_cost) + sum(contract['budget'][k] for k in ('cache_usd', 'head_usd')) > contract['budget']['account_main_limit_usd']:
        raise RuntimeError('account 1 main allocation would exceed 25 USD; no pilot launched')
    live = workspace.billing.rates()
    rates = {k: float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g')}
    call = pipeline.spawn(run_path, payload, rates)
    baseline.write_json(LAUNCH, {'run_directory': run_path.removeprefix('/results'),
                                'function_call_id': call.object_id, 'payload': payload})
    print(json.dumps({'run_directory': run_path, 'call_id': call.object_id, 'cache_cap_usd': 2.0}))


def collect():
    launch = json.loads(LAUNCH.read_text())
    directory = launch['run_directory']
    out = ROOT / 'head-pilot'
    for name in ('status', 'prepare', 'fold-0', 'fold-1', 'full'):
        try:
            data = b''.join(baseline.results.read_file(f'{directory}/{name}.json'))
        except FileNotFoundError:
            continue
        baseline.write_json(out / f'cache-{name}.json', json.loads(data))
    history = b''.join(baseline.results.read_file(f'{directory}/ledger.jsonl'))
    target = baseline.REPO / 'artifacts/modal/head-cache-ledger.jsonl'
    target.write_bytes(history)
    print((out / 'cache-status.json').read_text())


if __name__ == '__main__':
    collect()
