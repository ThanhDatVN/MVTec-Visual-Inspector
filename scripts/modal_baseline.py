"""M02a: sequential, capped full-bank component reproduction, with durable outputs.

    python scripts/modal_env.py --account 1 -- modal run --detach scripts/modal_baseline.py

Run prepare_baseline first. Stops at the first failed numerical gate. The learned v6
head is a later gate; component completion alone never counts as v6 reproduction.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal
from modal_pilot import REPO, data, image, mounts, results

app = modal.App('mvi-modal-baseline', image=image)
OUT = REPO / 'reports/studies/modal/baseline'


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def remote_paths(cat: str):
    from inspector.utils.hashing import hash_object

    base = Path('/data/baseline') / cat
    manifest = json.loads((base / 'manifest.json').read_text())
    from inspector.config import load_config
    from inspector.runner import implementation_id
    from inspector.utils.hashing import hash_file

    identity = {'manifest_hash': manifest['manifest_hash'], 'implementation_id': implementation_id(),
                'worker_sha256': hash_file(__file__),
                'recipes': [load_config(p) for p in (
                    '/workspace/configs/data/mvtec_ad2.yaml',
                    '/workspace/configs/recipes/candidate-v5-component-dinov3hplus.yaml',
                    '/workspace/configs/recipes/candidate-v3-patchcore-1280.yaml')]}
    directory = Path('/results/baseline') / cat / hash_object(identity)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    return base, manifest, identity, directory


@app.function(cpu=4, memory=16384, timeout=600, volumes=mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare_category(cat: str, archive_sha256: str, manifest_hash: str) -> dict:
    import tarfile
    import urllib.request

    from modal_public_data import extract_public, public_files

    from inspector.utils.hashing import hash_file, hash_object

    start = time.perf_counter()
    archive = Path('/data/baseline-bundles') / f'{cat}.tar'
    if hash_file(archive) != archive_sha256:
        raise ValueError('uploaded archive checksum mismatch')
    base = Path('/data/baseline') / cat
    base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(base, filter='data')
    manifest = json.loads((base / 'manifest.json').read_text())
    body = {k: v for k, v in manifest.items() if k != 'manifest_hash'}
    if manifest['manifest_hash'] != manifest_hash or hash_object(body) != manifest_hash:
        raise ValueError('manifest hash mismatch')
    wanted = public_files(manifest)
    missing = [rel for rel, digest in wanted.items()
               if not (base / 'data' / rel).is_file() or hash_file(base / 'data' / rel) != digest]
    if missing:
        print(f'{cat}: fetching {len(missing)} public files from official archive on CPU', flush=True)
        request = urllib.request.Request(manifest['source_archive']['url'],
                                         headers={'User-Agent': 'Mozilla/5.0'})
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                extract_public(response, base / 'data', wanted,
                               lambda n: print(f'{cat}: verified {n} public files', flush=True))
        except OSError as exc:
            # HTTPError contains an unpicklable response stream; return a plain exception.
            raise RuntimeError(f'official public archive transfer failed: {type(exc).__name__}') from None
    for entry in manifest['entries']:
        if entry['split'] not in ('train', 'validation', 'test_public'):
            raise ValueError('non-public split in bundle')
        for key, digest in (('id', 'sha256'), ('mask', 'mask_sha256')):
            if entry[key] and hash_file(base / 'data' / entry[key]) != entry[digest]:
                raise ValueError('data checksum mismatch')
    for kind, ref in manifest['reference'].items():
        for name, digest in ref['files'].items():
            if hash_file(base / 'reference' / kind / name) != digest:
                raise ValueError('reference checksum mismatch')
    # Both checkpoints were downloaded and hashed during M01; reject missing weights.
    if not list(Path('/cache/hf').rglob('model.safetensors')):
        raise ValueError('run the M01 checkpoint preparation first')
    data.commit()
    return {'status': 'prepared', 'category': cat, 'seconds': time.perf_counter() - start,
            'manifest_hash': manifest_hash}


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1800, volumes=mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def score_category(cat: str) -> dict:
    import gc

    import numpy as np
    import torch
    from modal_bank_checkpoint import restore_fitted_bank, save_fitted_bank

    from inspector.config import deep_merge, load_config
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions
    from inspector.runner import prepare
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    os.chdir('/workspace')
    torch.set_num_threads(4)
    seed_everything(0)
    started = time.perf_counter()
    base, manifest, identity, directory = remote_paths(cat)
    marker = directory / 'scored.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        if all(hash_file(directory / p) == h for p, h in previous['files'].items()):
            return {**previous, 'reused': True}
        raise ValueError('completed prediction cache is corrupt')
    rows = []
    for method, recipe in (('tiled_knn', 'configs/recipes/candidate-v5-component-dinov3hplus.yaml'),
                           ('patchcore', 'configs/recipes/candidate-v3-patchcore-1280.yaml')):
        seed_everything(manifest['config']['seed'])
        cfg = deep_merge(load_config('configs/data/mvtec_ad2.yaml'), load_config(recipe))
        if method == 'tiled_knn':
            cfg['model']['tile_batch'] = manifest['config']['tile_batch']
        _, model, indices = prepare(cfg, method=method, category=cat, seed=0,
                                    data_root=str(base / 'data'), role='development')
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        provenance = {**identity, 'method': method, 'category': cat,
                      'train_manifest': manifest['content_manifests']['train']}
        bank = directory / method / 'bank'
        if method == 'tiled_knn' and (bank / 'meta.json').exists():
            restore_fitted_bank(model, bank, expected_provenance=provenance)
        else:
            print(f'{cat}/{method}: fit {len(indices["train"])} full training normals', flush=True)
            model.fit(indices['train'])
            if method == 'tiled_knn':
                save_fitted_bank(model, bank, provenance=provenance)
                results.commit()
        fit_s = time.perf_counter() - t
        timings = []
        for split in ('validation', 'test_public'):
            shard = directory / method / f'{split}-complete.json'
            if shard.exists():
                info = json.loads(shard.read_text())
                if all(hash_file(directory / method / p) == h for p, h in info['files'].items()):
                    continue
                raise ValueError('prediction shard checksum mismatch')
            predictions = SplitPredictions.from_model(model, indices[split])
            if not all(np.isfinite(m).all() for m in predictions.raw_maps):
                raise ValueError('nonfinite model map')
            predictions.save(directory / method, relative_to=base / 'data')
            files = {p.name: hash_file(p) for p in (directory / method).glob(f'{split}.*')}
            write_json(shard, {'files': files})
            print(f'{cat}/{method}: saved {split}, {len(predictions)} images', flush=True)
            results.commit()
            del predictions
        # 100 warm images or the full test split when smaller; decode is excluded.
        for i, sample in enumerate(list(indices['test_public'])[:100]):
            image_ = load_image(sample.image_path)
            if i == 0:
                for _ in range(2):
                    model.predict_raw(image_)
            torch.cuda.synchronize()
            t = time.perf_counter()
            model.predict_raw(image_)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - t)
        rows.append({'method': method, 'fit_seconds': fit_s, 'fit_extra': model.fit_extra(),
                     'timed_images': len(timings), 'p95_ms': float(np.quantile(timings, .95) * 1000),
                     'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    record = {'status': 'scored', 'category': cat, 'identity': identity, 'rows': rows,
              'device': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
              'seconds': time.perf_counter() - started,
              'files': {p.relative_to(directory).as_posix(): hash_file(p)
                        for p in directory.glob('*/*') if p.is_file()}}
    write_json(marker, record)
    results.commit()
    return json.loads(json.dumps(record, default=str))


@app.function(cpu=4, memory=16384, timeout=600, volumes=mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def evaluate_category(cat: str) -> dict:
    from inspector.evaluate import SplitPredictions, evaluate
    from inspector.runner import eval_config_from_config

    os.chdir('/workspace')
    started = time.perf_counter()
    base, manifest, identity, directory = remote_paths(cat)
    rows = []
    for method, ref in manifest['reference'].items():
        # Rescore both stored float16 maps with the same evaluator, masks and conventions.
        config = {'evaluation': ref['spec']['evaluation']}
        metrics = {}
        aligned = None
        for name, path in (('reference', base / 'reference' / method), ('current', directory / method)):
            val, test = [SplitPredictions.load(path, s, root=base / 'data')
                         for s in ('validation', 'test_public')]
            identities = [(p.ids, p.labels.tolist(), p.native_sizes) for p in (val, test)]
            if aligned is not None and identities != aligned:
                raise ValueError('reference/current image identities differ')
            aligned = identities
            metrics[name] = evaluate(val, test, eval_config_from_config(config))
        difference = {k: metrics['current'][k] - metrics['reference'][k]
                      for k in manifest['config']['gate_metrics']}
        rows.append({'method': method, 'metrics': metrics, 'difference': difference,
                     'numeric_gate': all(abs(v) <= manifest['config']['numeric_tolerance']
                                         for v in difference.values())})
    record = {'status': 'completed', 'stage': 'M02a', 'category': cat, 'identity': identity,
              'rows': rows, 'numeric_gate': all(r['numeric_gate'] for r in rows),
              'seconds': time.perf_counter() - started,
              'v6_learned_head_reproduced': False}
    write_json(directory / 'evaluation.json', record)
    results.commit()
    return json.loads(json.dumps(record, default=str))


def reserve(ledger: Path, *, category: str, action: str, hourly: float, seconds: int, cap: float):
    history = [json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
    amount = hourly * (seconds + 30) / 3600
    if sum(x['reserved_usd'] for x in history) + amount > cap:
        raise RuntimeError('M02 reservation cap reached; no further compute launched')
    entry = {'category': category, 'action': action, 'account': 1, 'reserved_usd': amount,
             'hourly_usd': hourly, 'started_utc': time.time()}
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(entry) + '\n')


@app.local_entrypoint()
def main(categories: str = ''):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('M02 is assigned to account 1')
    bundle_root = REPO / 'artifacts/modal/baseline'
    bundles = json.loads((bundle_root / 'bundles.json').read_text())
    cfg = json.loads((bundle_root / f'{bundles[0]["category"]}.json').read_text())['config']
    requested = categories.split(',') if categories else cfg['categories']
    if any(cat not in cfg['categories'] for cat in requested):
        raise ValueError('category outside frozen protocol')
    rates = modal.Workspace.from_context().billing.rates()
    cpu_hourly = 4 * float(rates['cpu_hour_cost']) + 16 * float(rates['mem_gib_hour_cost'])
    gpu_hourly = float(rates['gpu_hour_cost_a10g']) + 4 * float(rates['cpu_hour_cost']) + 32 * float(rates['mem_gib_hour_cost'])
    ledger = bundle_root / 'ledger.jsonl'
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'status.json', {'status': 'running', 'requested': requested, 'completed': []})
    completed = []
    for cat in requested:
        bundle = next(b for b in bundles if b['category'] == cat)
        with data.batch_upload(force=True) as batch:
            batch.put_file(bundle_root / f'{cat}.tar', f'/baseline-bundles/{cat}.tar')
        for action, hourly, timeout, fn, args in (
            ('prepare', cpu_hourly, 600, prepare_category, (cat, bundle['archive_sha256'], bundle['manifest_hash'])),
            ('score', gpu_hourly, 1800, score_category, (cat,)),
            ('evaluate', cpu_hourly, 600, evaluate_category, (cat,)),
        ):
            reserve(ledger, category=cat, action=action, hourly=hourly, seconds=timeout, cap=cfg['cap_usd'])
            print(f'M02 {cat}: {action}', flush=True)
            record = fn.remote(*args)
            write_json(OUT / f'{cat}-{action}.json', record)
            if action == 'evaluate':
                completed.append(cat)
                passed = record['numeric_gate']
                write_json(OUT / 'status.json', {'status': 'running' if passed else 'gate_failed',
                                                'requested': requested, 'completed': completed,
                                                'last_category': cat, 'numeric_gate': passed})
                print(json.dumps({'category': cat, 'numeric_gate': passed,
                                  'differences': [r['difference'] for r in record['rows']]}), flush=True)
                if not passed:
                    print('Stopped: full-bank components differ; investigate before model research.', flush=True)
                    return
    write_json(OUT / 'status.json', {'status': 'completed', 'requested': requested, 'completed': completed,
                                    'v6_learned_head_reproduced': False})


if __name__ == '__main__':
    raise SystemExit('Launch with modal run, not python')
