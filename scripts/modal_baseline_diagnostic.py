"""Audit rice provenance/maps, then compare SDPA implementations on validation normals.

No full-bank refit and no test-label-based backend choice in this diagnostic.
"""

from __future__ import annotations

import json
import os
import time

import modal
import modal_baseline as worker

app = modal.App('mvi-modal-numeric-diagnostic', image=worker.image)
CONFIG = worker.REPO / 'configs/experiments/modal/numeric-diagnostic-v1.json'
OUT = worker.REPO / 'reports/studies/modal/diagnostic'


def differences(first, second):
    import numpy as np

    absolute, relative = [], []
    for a, b in zip(first, second):
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('unaligned or nonfinite diagnostic map')
        delta = a.astype(np.float64) - b.astype(np.float64)
        absolute.append(float(np.max(np.abs(delta))))
        relative.append(float(np.sqrt(np.mean(delta**2)) / max(np.sqrt(np.mean(b.astype(float)**2)), 1e-15)))
    return {'maximum_absolute_error': max(absolute), 'mean_relative_rms_error': float(np.mean(relative)),
            'maximum_relative_rms_error': max(relative)}


@app.function(cpu=4, memory=16384, timeout=600, volumes=worker.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def audit(config: dict) -> dict:
    from pathlib import Path

    import cv2
    import numpy as np
    from scipy.stats import spearmanr

    from inspector.config import deep_merge, load_config
    from inspector.evaluate import SplitPredictions
    from inspector.runner import prepare
    from inspector.utils.hashing import hash_file

    os.chdir('/workspace')
    cv2.setNumThreads(4)
    start = time.perf_counter()
    cat = config['category']
    base, manifest, identity, directory = worker.remote_paths(cat)
    evaluation = json.loads((directory / 'evaluation.json').read_text())
    if evaluation['identity'] != identity:
        raise ValueError('baseline worker identity changed; do not audit another cache')
    record = {'category': cat, 'identity': identity, 'status': 'completed', 'models': {}}
    for method, recipe in (('tiled_knn', 'candidate-v5-component-dinov3hplus'),
                           ('patchcore', 'candidate-v3-patchcore-1280')):
        reference = manifest['reference'][method]
        cfg = deep_merge(load_config('configs/data/mvtec_ad2.yaml'),
                         load_config(f'configs/recipes/{recipe}.yaml'))
        spec, model, indices = prepare(cfg, method=method, category=cat, seed=config['seed'],
                                       data_root=base / 'data', role='development')
        current = spec.identity()
        equal = {key: current[key] == reference['spec'][key]
                 for key in ('dataset', 'model', 'transform', 'seed', 'evaluation')}
        original = json.loads((base / 'reference' / method / 'result.json').read_text())
        contents = {name: indices[name].manifest()['manifest_sha256']
                    for name in ('train', 'validation', 'test_public')}
        historical = original['provenance']['dataset_manifests']
        same_data = all(contents[name] == manifest['content_manifests'][name] == historical[name]
                        for name in contents)
        row = {'spec_equal': equal, 'historical_and_current_contents_equal': same_data, 'splits': {}}
        for split in ('validation', 'test_public'):
            ref = SplitPredictions.load(base / 'reference' / method, split, root=base / 'data')
            cur = SplitPredictions.load(directory / method, split, root=base / 'data')
            if ref.ids != cur.ids or not np.array_equal(ref.labels, cur.labels):
                raise ValueError('diagnostic image alignment differs')
            row['splits'][split] = {**differences(cur.raw_maps, ref.raw_maps),
                                    'images': len(cur),
                                    'maximum_image_score_delta': float(np.max(np.abs(cur.scores - ref.scores))),
                                    'image_score_spearman': float(spearmanr(cur.scores, ref.scores).statistic)}
        record['models'][method] = row
        del model
    weights = json.loads(Path('/results/preparation.json').read_text())['checkpoint_sha256']
    record['checkpoint_hashes_equal_m01'] = all(hash_file(Path('/cache') / p) == h for p, h in weights.items())
    record['provenance_gate'] = record['checkpoint_hashes_equal_m01'] and all(
        all(r['spec_equal'].values()) and r['historical_and_current_contents_equal']
        for r in record['models'].values())
    record['seconds'] = time.perf_counter() - start
    worker.write_json(Path('/results/diagnostics/rice/audit.json'), record)
    worker.results.commit()
    return json.loads(json.dumps(record))


@app.function(gpu='A10', cpu=4, memory=32768, timeout=180, volumes=worker.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def validation_backends(config: dict) -> dict:
    from contextlib import nullcontext
    from pathlib import Path

    import numpy as np
    import torch
    from modal_bank_checkpoint import restore_fitted_bank
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from inspector.config import deep_merge, load_config
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions
    from inspector.runner import prepare
    from inspector.utils.hashing import hash_object
    from inspector.utils.seed import seed_everything

    os.chdir('/workspace')
    torch.set_num_threads(4)
    seed_everything(config['seed'])
    start = time.perf_counter()
    cat = config['category']
    base, manifest, identity, directory = worker.remote_paths(cat)
    cfg = deep_merge(load_config('configs/data/mvtec_ad2.yaml'),
                     load_config('configs/recipes/candidate-v5-component-dinov3hplus.yaml'))
    _, model, indices = prepare(cfg, method='tiled_knn', category=cat, seed=config['seed'],
                                data_root=base / 'data', role='development')
    provenance = {**identity, 'method': 'tiled_knn', 'category': cat,
                  'train_manifest': manifest['content_manifests']['train']}
    restore_fitted_bank(model, directory / 'tiled_knn/bank', expected_provenance=provenance)
    selected = sorted(indices['validation'], key=lambda s: hash_object(
        {'category': cat, 'id': s.rel_id(indices['validation'].root)}))[:config['validation_images']]
    ids = [s.rel_id(indices['validation'].root) for s in selected]
    refs = SplitPredictions.load(base / 'reference/tiled_knn', 'validation')
    cache = SplitPredictions.load(directory / 'tiled_knn', 'validation')
    ref_maps = [refs.raw_maps[refs.ids.index(i)] for i in ids]
    cached_maps = [cache.raw_maps[cache.ids.index(i)] for i in ids]
    images = [load_image(s.image_path) for s in selected]
    record = {'status': 'completed', 'category': cat, 'identity': identity, 'validation_ids': ids,
              'selection_hash': hash_object(ids), 'backends': {}, 'device': torch.cuda.get_device_name()}
    mapping = {'math': SDPBackend.MATH, 'efficient': SDPBackend.EFFICIENT_ATTENTION}
    for backend in config['backends']:
        context = nullcontext() if backend == 'default' else sdpa_kernel(mapping[backend])
        try:
            with context:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    model.predict_raw(images[0])
                    torch.cuda.synchronize()
                maps = [model.predict_raw(image).raw_map.astype(np.float16).astype(np.float32) for image in images]
            record['backends'][backend] = {
                'status': 'completed', 'vs_historical': differences(maps, ref_maps),
                'vs_cached_a10': differences(maps, cached_maps),
                'sdpa_operators': sorted({e.key for e in prof.key_averages() if 'scaled_dot_product' in e.key})}
        except RuntimeError as exc:
            record['backends'][backend] = {'status': 'unsupported', 'reason': str(exc)[:800]}
    record['seconds'] = time.perf_counter() - start
    worker.write_json(Path('/results/diagnostics/rice/validation-backends.json'), record)
    worker.results.commit()
    return json.loads(json.dumps(record))


@app.function(cpu=4, memory=16384, timeout=120, volumes=worker.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def public_scope() -> dict:
    from pathlib import Path

    from modal_numeric_checks import compare_public_dataset

    from inspector.config import deep_merge, load_config
    from inspector.runner import prepare
    from inspector.utils.hashing import hash_file

    os.chdir('/workspace')
    start = time.perf_counter()
    path = Path('/results/diagnostics/rice/audit.json')
    record = json.loads(path.read_text())
    _, manifest, identity, _ = worker.remote_paths('rice')
    if record['identity'] != identity:
        raise ValueError('do not amend an audit from a different baseline')
    record['initial_audit_sha256'] = hash_file(path)
    for method, recipe in (('tiled_knn', 'candidate-v5-component-dinov3hplus'),
                           ('patchcore', 'candidate-v3-patchcore-1280')):
        cfg = deep_merge(load_config('configs/data/mvtec_ad2.yaml'), load_config(f'configs/recipes/{recipe}.yaml'))
        spec, _, _ = prepare(cfg, method=method, category='rice', seed=0,
                              data_root='/data/baseline/rice/data', role='development')
        record['models'][method]['public_dataset_comparison'] = compare_public_dataset(
            spec.identity()['dataset'], manifest['reference'][method]['spec']['dataset'])
    record['provenance_gate'] = record['checkpoint_hashes_equal_m01'] and all(
        all(v for key, v in r['spec_equal'].items() if key != 'dataset')
        and r['public_dataset_comparison']['operative_equal'] and r['historical_and_current_contents_equal']
        for r in record['models'].values())
    record['seconds'] = time.perf_counter() - start
    worker.write_json(Path('/results/diagnostics/rice/audit-public.json'), record)
    worker.results.commit()
    return json.loads(json.dumps(record))


@app.local_entrypoint()
def main(action: str = 'audit'):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('M02 diagnostics belong to account 1')
    config = json.loads(CONFIG.read_text())
    rates = modal.Workspace.from_context().billing.rates()
    hourly = 4 * float(rates['cpu_hour_cost']) + (16 if action in ('audit', 'public') else 32) * float(rates['mem_gib_hour_cost'])
    if action == 'backends':
        previous = json.loads((OUT / 'rice-public.json').read_text())
        if not previous['provenance_gate']:
            raise ValueError('resolve provenance mismatch before backend tests')
        hourly += float(rates['gpu_hour_cost_a10g'])
        timeout, function = config['gpu_timeout_seconds'], validation_backends
    elif action == 'audit':
        timeout, function = config['cpu_timeout_seconds'], audit
    elif action == 'public':
        timeout, function = 120, lambda _: public_scope.remote()
    else:
        raise ValueError('action must be audit, public or backends')
    worker.reserve(worker.REPO / 'artifacts/modal/baseline/ledger.jsonl', category='rice',
                   action=f'diagnostic-{action}', hourly=hourly, seconds=timeout, cap=config['stage_cap_usd'])
    record = function(config) if action == 'public' else function.remote(config)
    worker.write_json(OUT / f'rice-{action}.json', record)
    print(json.dumps(record, indent=2))
