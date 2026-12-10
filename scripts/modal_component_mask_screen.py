"""Normal-gated CPU mask experiment on immutable account-1 component caches."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from contextlib import suppress
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import reserve_call, retry_failed_controller

app = modal.App('mvi-component-preserving-mask', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/component-preserving-mask'
LAUNCH = ROOT / 'launch.json'


def attempt(payload, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    action = stage + '-' + uuid.uuid4().hex[:12]
    reserve_call(Path(directory) / 'ledger.jsonl', account=1, action=action, hourly=hourly,
                 seconds=seconds, cap=payload['contract']['budget_usd'])
    baseline.results.commit()
    start = time.perf_counter()
    try:
        result = function()
        status, error = 'completed', None
    except Exception as exc:
        result, status, error = None, 'failed', f'{type(exc).__name__}: {str(exc)[:1200]}'
    baseline.write_json(Path(directory) / 'attempts' / f'{action}.json',
                        {'stage': stage, 'status': status, 'seconds': time.perf_counter() - start,
                         'hourly_usd': hourly, 'error': error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return result


def load_components(cat, payload, split):
    import cv2
    from ad2_e21_fusion import p95
    from modal_round2_common import frozen_baseline_paths

    from inspector.evaluate import SplitPredictions
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    baseline.data.reload()
    base, manifest, _, original = frozen_baseline_paths(cat, payload['controls'][cat])
    scored = json.loads((original / 'scored.json').read_text())
    for method in ('tiled_knn', 'patchcore'):
        for suffix in ('maps.npz', 'predictions.json'):
            name = f'{method}/{split}.{suffix}'
            if hash_file(original / name) != scored['files'][name]:
                raise ValueError('frozen component predictions changed')
    parts = [SplitPredictions.load(original / m, split, root=base / 'data') for m in ('tiled_knn', 'patchcore')]
    if parts[0].ids != parts[1].ids or parts[0].native_sizes != parts[1].native_sizes:
        raise ValueError('component image geometry differs')
    sigmas = [manifest['reference'][m]['spec']['evaluation']['smoothing_sigma'] for m in ('tiled_knn', 'patchcore')]
    norms = [p95(p, s) for p, s in zip(parts, sigmas)] if split == 'validation' else None
    return base, parts, sigmas, norms


def fused(parts, sigmas, norms):
    from dataclasses import replace

    import numpy as np
    from ad2_e21_fusion import quarter

    maps = [np.maximum(quarter(a) / norms[0], quarter(b) / norms[1])
            for a, b in zip(*(p.native_maps(s) for p, s in zip(parts, sigmas)))]
    return replace(parts[0], raw_maps=maps, input_sizes=list(parts[0].native_sizes),
                   scores=np.array([float(m.max()) for m in maps]))


def policy(payload):
    from server_export_submission import mask_policy

    from inspector.config import load_config
    from inspector.utils.hashing import hash_file

    helper = Path('/workspace/scripts/modal_component_preserving_mask.py')
    if hash_file(helper) != payload['candidate_source_sha256']:
        raise ValueError('registered candidate implementation changed')
    name, gains, rule = mask_policy(load_config('/workspace/configs/recipes/candidate-v5-fusion.yaml'))
    if rule.min_area != 0 or rule.mark != .9:
        raise ValueError('image-decision invariant requires the frozen v5 policy')
    return name, gains, rule


def compute_normal(cat, payload, directory):
    import numpy as np
    from modal_component_preserving_mask import apply_preserving_components
    from modal_round2_common import load_category_result, save_category_result
    from PIL import Image

    from inspector.postproc.binarize import validation_thresholds

    folder = Path(directory) / 'normal' / cat
    key = fingerprint({'payload': payload, 'category': cat, 'stage': 'normal'})
    cached = load_category_result(folder, key)
    if cached:
        return cached['rows']
    base, parts, sigmas, norms = load_components(cat, payload, 'validation')
    if any(np.any(p.labels) for p in parts):
        raise ValueError('normal gate received anomalous images')
    name, gains, rule = policy(payload)
    val = fused(parts, sigmas, norms)
    lo, hi = val.raw_range()
    tau = validation_thresholds(val.native_maps(0.), lo, hi, gains=gains)[name]
    if tau != payload['anchor_audit'][cat]['threshold']:
        raise ValueError('normal calibration differs from exact frozen mask control')
    row = {'images': len(val.ids), 'pixels': 0, 'control_fp_pixels': 0, 'candidate_fp_pixels': 0,
           'image_decisions_identical': True, 'control_mask_subset_of_candidate': True,
           'control_rejected': 0, 'candidate_rejected': 0, 'tau': tau, 'norms': norms, 'rule': rule.as_dict()}
    for i, native in enumerate(val.native_maps(0.)):
        old, new = rule.apply(native, tau), apply_preserving_components(native, tau, rule)
        row['pixels'] += native.size
        row['control_fp_pixels'] += int(old.sum())
        row['candidate_fp_pixels'] += int(new.sum())
        row['control_rejected'] += int(old.any())
        row['candidate_rejected'] += int(new.any())
        row['image_decisions_identical'] &= bool(old.any() == new.any())
        row['control_mask_subset_of_candidate'] &= not bool(np.any(old & ~new))
        for arm, mask in (('control', old), ('candidate', new)):
            target = folder / arm / f'{i:04d}.png'
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(target)
    val.save(folder / 'maps', relative_to=base / 'data')
    baseline.write_json(folder / 'normal.json', row)
    save_category_result(folder, key, row, {'normal_only': True, 'candidate_public_images_opened': 0})
    baseline.results.commit()
    return row


def compute_public(cat, payload, directory):
    import shutil

    import numpy as np
    from modal_component_mask_core import metrics, normal_gate
    from modal_component_preserving_mask import apply_preserving_components
    from modal_head_common import save_npz, verified
    from modal_round2_common import load_category_result, save_category_result
    from PIL import Image

    from inspector.utils.hashing import hash_file

    all_normal = {c: json.loads((Path(directory) / 'normal' / c / 'normal.json').read_text()) for c in payload['contract']['categories']}
    if not normal_gate(all_normal, payload['contract'])['passed']:
        raise ValueError('public access forbidden after a normal gate failure')
    folder = Path(directory) / 'public' / cat
    key = fingerprint({'payload': payload, 'category': cat, 'stage': 'public'})
    cached = load_category_result(folder, key)
    if cached:
        return cached['rows']
    _, parts, sigmas, _ = load_components(cat, payload, 'test_public')
    _, _, rule = policy(payload)
    calibration = all_normal[cat]
    tau = calibration['tau']
    pred = fused(parts, sigmas, calibration['norms'])
    map_sha = {}
    for suffix, expected in payload['anchor_audit'][cat]['map_files_sha256'].items():
        source = Path('/results' + payload['canonical_maps'][cat]) / f'test_public.{suffix}'
        if hash_file(source) != expected:
            raise ValueError('canonical continuous map changed')
        for arm in ('control', 'candidate'):
            target = folder / arm / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if hash_file(target) != expected:
                raise ValueError('continuous map copy changed')
        map_sha[suffix] = expected
    counts = {arm: {s: np.zeros(7, dtype=np.int64) for s in ('all', 'regular', 'shift')} for arm in ('control', 'candidate')}
    paired = []
    for i, (native, truth) in enumerate(zip(pred.native_maps(0.), pred.masks())):
        shard = folder / 'image-checkpoints' / f'{i:04d}.npz'
        shard_key = fingerprint({'category_key': key, 'id': pred.ids[i]})
        if verified(shard, shard_key):
            with np.load(shard, allow_pickle=False) as z:
                old, new, values = z['control'].astype(bool), z['candidate'].astype(bool), z['counts'].copy()
        else:
            old, new = rule.apply(native, tau), apply_preserving_components(native, tau, rule)
            if old.any() != new.any() or np.any(old & ~new):
                raise ValueError('classification or pixel containment invariant failed')
            label = bool(pred.labels[i])
            values = []
            for mask in (old, new):
                reject = bool(mask.any())
                values.append([int(np.sum(mask & truth)), int(np.sum(mask & ~truth)), int(np.sum(~mask & truth)),
                               int(reject and label), int(reject and not label), int(not reject and label), int(not reject and not label)])
            values = np.asarray(values, dtype=np.int64)
            save_npz(shard, {'control': old.astype(np.uint8), 'candidate': new.astype(np.uint8), 'counts': values}, shard_key)
        paired.append(values.tolist())
        for arm, mask, values_arm in zip(('control', 'candidate'), (old, new), values):
            for subset in ('all', 'regular' if pred.ids[i].endswith('_regular.png') else 'shift'):
                counts[arm][subset] += values_arm
            target = folder / arm / 'masks' / f'{i:04d}.png'
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(target)
        if i % 40 == 0:
            print(f'{cat}: mask comparison {i + 1}/{len(pred.ids)}', flush=True)
    rows = {arm: {s: metrics(c, payload['anchor'][cat][s]['aupro_005']) for s, c in subsets.items()} for arm, subsets in counts.items()}
    for subset in ('all', 'regular', 'shift'):
        for field in ('pixel_counts', 'image_counts'):
            if rows['control'][subset][field] != payload['anchor'][cat][subset][field]:
                raise ValueError('recomputed control differs from frozen report-19 counts')
    row = {'category': cat, 'rows': rows,
           'paired_counts': {'ids': pred.ids, 'labels': pred.labels.tolist(), 'counts': paired},
           'audit': {'map_files_sha256': map_sha, 'maps_byte_identical': True, 'control_counts_exact': True,
                     'image_decisions_identical': all(c[0][3:] == c[1][3:] for c in paired)}, 'promotion': False}
    baseline.write_json(folder / 'result.json', row)
    save_category_result(folder, key, row, row['audit'])
    baseline.results.commit()
    return row


@app.function(cpu=4, memory=16384, timeout=180, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def normal_category(cat, payload, directory, rates):
    return attempt(payload, directory, cat + '-normal', 180, rates['cpu'], lambda: compute_normal(cat, payload, directory))


@app.function(cpu=4, memory=16384, timeout=480, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def public_category(cat, payload, directory, rates):
    return attempt(payload, directory, cat + '-public', 480, rates['cpu'], lambda: compute_public(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates, resume=False):
    from modal_component_mask_core import normal_gate
    from modal_round2_common import load_category_result

    baseline.results.reload()
    folder = Path(directory)
    previous = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else None
    if previous and previous['status'] in ('completed', 'stopped_normal_gate'):
        return previous
    calls_path = folder / 'calls.json'
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else {}
    if retry_failed_controller(resume, previous):
        baseline.write_json(folder / ('prior-calls-' + uuid.uuid4().hex[:12] + '.json'), calls)
        calls = {}
    status = {'status': 'running', 'phase': 'normal_gate', 'promotion': False}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()

    try:
        reserve_call(folder / 'ledger.jsonl', account=1, action='controller-' + uuid.uuid4().hex[:12],
                     hourly=rates['controller'], seconds=7200, cap=payload['contract']['budget_usd'])
        persist()
        for stage, function in (('normal', normal_category), ('public', public_category)):
            if stage == 'public':
                normals = {c: json.loads((folder / 'normal' / c / 'normal.json').read_text()) for c in payload['contract']['categories']}
                gate = normal_gate(normals, payload['contract'])
                baseline.write_json(folder / 'normal-gates.json', gate)
                baseline.results.commit()
                if not gate['passed']:
                    baseline.write_json(folder / 'result.json', {'status': 'stopped_normal_gate', 'normal_gate': gate,
                                                                 'candidate_public_images_scored': 0, 'promotion': False})
                    status.update(status='stopped_normal_gate', phase='normal_gate_failed_no_public_scoring')
                    persist()
                    return status
            for cat in payload['contract']['categories']:
                status['phase'] = stage + '-' + cat
                persist()
                marker = folder / stage / cat / 'category-complete.json'
                if marker.exists():
                    load_category_result(marker.parent, fingerprint({'payload': payload, 'category': cat, 'stage': stage}))
                    continue
                name = stage + '-' + cat
                if name not in calls:
                    call = function.spawn(cat, payload, directory, rates)
                    calls[name] = call.object_id
                    baseline.write_json(calls_path, calls)
                    baseline.results.commit()
                modal.FunctionCall.from_id(calls[name]).get()
                baseline.results.reload()
        from modal_mask_statistics import paired_object_bootstrap

        categories = {c: json.loads((folder / 'public' / c / 'result.json').read_text()) for c in payload['contract']['categories']}
        bootstrap = paired_object_bootstrap({c: r['paired_counts'] for c, r in categories.items()},
                                            resamples=payload['contract']['decision']['bootstrap_resamples'],
                                            seed=payload['contract']['decision']['bootstrap_seed'])
        baseline.write_json(folder / 'result.json', {'status': 'completed', 'categories': categories, 'bootstrap': bootstrap,
                                                    'normal_gate': gate, 'promotion': False})
        status.update(status='completed', phase='eight_category_mask_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(resume: bool = False):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('this CPU experiment reuses account-1 canonical maps')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/component-preserving-mask-screen-v1.json').read_text())
    if cfg['budget_usd'] + cfg['prior_round2_cap_usd'] > cfg['round2_allocation_usd']:
        raise ValueError('round2 account allocation exceeded')
    old_root = baseline.REPO / 'reports/studies/modal/full-mask-screen'
    full, previous = (json.loads((old_root / name).read_text()) for name in ('result.json', 'launch.json'))
    payload = {'contract': cfg, 'controls': previous['payload']['controls'],
               'anchor': {cat: full['rows'][cat]['control'] for cat in cfg['categories']}, 'anchor_audit': full['audit'],
               'canonical_maps': {cat: previous['remote_directory'] + f'/compositions/{cat}/{cat}/control'
                                  if cat in previous['payload']['contract']['categories'] else
                                  previous['payload']['old_composition'] + f'/{cat}/control' for cat in cfg['categories']},
               'candidate_source_sha256': hashlib.sha256((baseline.REPO / 'scripts/modal_component_preserving_mask.py').read_bytes()).hexdigest()}
    workspace = modal.Workspace.from_context()
    if float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('account main cap would be exceeded')
    live = workspace.billing.rates()
    cpu, mem = float(live['cpu_hour_cost']), float(live['mem_gib_hour_cost'])
    rates = {'cpu': 4 * cpu + 16 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 8 * rates['cpu'] * (210 + 510) / 3600 + rates['controller'] * 7230 / 3600
    if planned > cfg['budget_usd']:
        raise ValueError('live-rate worst-case reservations exceed the stage budget')
    directory = '/results/component-preserving-mask/' + fingerprint(payload)[:20]
    if resume:
        old = json.loads(LAUNCH.read_text())
        if old['payload']['contract'] != cfg:
            raise ValueError('resume cannot alter the frozen contract')
        baseline.write_json(ROOT / 'launch-history' / (old['function_call_id'] + '.json'), old)
        payload, directory = old['payload'], '/results' + old['remote_directory']
    call = pipeline.spawn(payload, directory, rates, resume=resume)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'function_call_id': call.object_id,
                               'payload': payload, 'rates': rates,
                               'execution_worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(json.dumps({'call_id': call.object_id, 'cap_usd': cfg['budget_usd'], 'planned_reservations_usd': planned}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    directory = launch['remote_directory']
    paths = ['status.json', 'result.json', 'normal-gates.json', 'ledger.jsonl']
    paths.extend(f'normal/{c}/normal.json' for c in launch['payload']['contract']['categories'])
    paths.extend(f'public/{c}/result.json' for c in launch['payload']['contract']['categories'])
    with suppress(FileNotFoundError):
        paths.extend('attempts/' + Path(e.path).name for e in baseline.results.listdir(directory + '/attempts'))
    for name in paths:
        try:
            raw = b''.join(baseline.results.read_file(directory + '/' + name))
        except FileNotFoundError:
            continue
        target = baseline.REPO / 'artifacts/modal/component-preserving-mask/ledger.jsonl' if name.endswith('.jsonl') else ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print((ROOT / 'status.json').read_text())
