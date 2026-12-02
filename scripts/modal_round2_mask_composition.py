"""Matched mask comparison with byte-identical frozen M02 continuous maps."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import (
    frozen_baseline_paths,
    load_category_result,
    reserve_call,
    save_category_result,
)

app = modal.App('mvi-round2-mask-composition', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/round2'
LAUNCH = ROOT / 'mask-composition-launch.json'


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def compare(payload, directory, rates):
    return compare_impl(payload, directory, rates)


def compare_impl(payload, directory, rates, reservation_action=None):
    # Modal preemptions re-enter the worker even with retries=0. Charge each entry
    # before importing the numerical stack or repeating any evaluation work.
    action = reservation_action or 'composition-attempt-' + uuid.uuid4().hex[:12]
    if reservation_action is None:
        reserve_call(Path(directory) / 'ledger.jsonl', account=1, action=action, hourly=rates['cpu'],
                     seconds=600, cap=payload['contract']['budget_usd'])
        baseline.results.commit()
    import shutil
    from dataclasses import replace

    import cv2
    import numpy as np
    from ad2_e21_fusion import p95, quarter
    from PIL import Image
    from server_export_submission import mask_policy

    from inspector.config import load_config
    from inspector.evaluate import SplitPredictions
    from inspector.metrics.aupro import PROAccumulator
    from inspector.postproc.binarize import validation_thresholds
    from inspector.utils.hashing import hash_file

    os.chdir('/workspace')
    started = time.perf_counter()
    cv2.setNumThreads(4)
    rows, audit = {}, {}
    for cat in payload['contract']['categories']:
        base, manifest, _identity, original = frozen_baseline_paths(cat, payload['controls'][cat])
        scored = json.loads((original / 'scored.json').read_text())
        for method in ('tiled_knn', 'patchcore'):
            for split in ('validation', 'test_public'):
                for suffix in ('maps.npz', 'predictions.json'):
                    name = f'{method}/{split}.{suffix}'
                    if hash_file(original / name) != scored['files'][name]:
                        raise ValueError('M02 frozen raw predictions changed')
        output = Path(directory) / cat
        ref_dir = Path('/results' + payload['references'][cat]) / cat
        key = fingerprint({'payload': payload, 'category': cat, 'algorithm': 'mask-composition-v1',
                           'scored_sha256': hash_file(original / 'scored.json'),
                           'reference_sha256': hash_file(ref_dir / 'inference.json')})
        saved = load_category_result(output, key)
        if saved is not None:
            rows[cat], audit[cat] = saved['rows'], saved['audit']
            print(f'{cat}: reused checksum-verified completed category', flush=True)
            continue
        vals = [SplitPredictions.load(original / m, 'validation', root=base / 'data') for m in ('tiled_knn', 'patchcore')]
        sigmas = [manifest['reference'][m]['spec']['evaluation']['smoothing_sigma'] for m in ('tiled_knn', 'patchcore')]
        norms = [p95(v, s) for v, s in zip(vals, sigmas)]

        def fuse(parts, norms=norms, sigmas=sigmas):
            if parts[0].ids != parts[1].ids:
                raise ValueError('component IDs differ')
            maps = [np.maximum(quarter(a) / norms[0], quarter(b) / norms[1])
                    for a, b in zip(*(p.native_maps(s) for p, s in zip(parts, sigmas)))]
            return replace(parts[0], raw_maps=maps, input_sizes=list(parts[0].native_sizes),
                           scores=np.array([float(m.max()) for m in maps]))

        name, gains, rule = mask_policy(load_config('configs/recipes/candidate-v5-fusion.yaml'))
        val = fuse(vals)
        lo, hi = val.raw_range()
        tau = validation_thresholds(val.native_maps(0.), lo, hi, gains=gains)[name]
        tests = [SplitPredictions.load(original / m, 'test_public', root=base / 'data') for m in ('tiled_knn', 'patchcore')]
        common = fuse(tests)
        control_mask_maps = iter(common.native_maps(0.))
        common.save(output / 'control', relative_to=base / 'data')
        (output / 'candidate').mkdir(parents=True, exist_ok=True)
        hashes = {}
        for suffix in ('maps.npz', 'predictions.json'):
            source = output / 'control' / f'test_public.{suffix}'
            copied = output / 'candidate' / source.name
            shutil.copyfile(source, copied)
            if hash_file(source) != hash_file(copied):
                raise ValueError('copied continuous maps changed')
            hashes[suffix] = hash_file(source)
        common = SplitPredictions.load(output / 'control', 'test_public', root=base / 'data')
        reference = SplitPredictions.load(ref_dir, 'test_public', root=base / 'data')
        if set(reference.ids) != set(common.ids):
            raise ValueError('released mask and M02 image IDs differ')
        if any(reference.labels[reference.ids.index(identity)] != common.labels[i]
               or reference.native_sizes[reference.ids.index(identity)] != common.native_sizes[i]
               for i, identity in enumerate(common.ids)):
            raise ValueError('released mask and M02 labels or native sizes differ')
        counts = {policy: {s: np.zeros(7, dtype=np.int64) for s in ('all', 'regular', 'shift')}
                  for policy in ('control', 'candidate')}
        rate = min(1., 2_000_000 / sum(w * h for w, h in common.native_sizes))
        pro = {s: PROAccumulator(negative_rate=rate, seed=0) for s in ('all', 'regular', 'shift')}
        for i, (native, truth) in enumerate(zip(common.native_maps(0.), common.masks())):
            original_native = next(control_mask_maps)
            # Control masks use the unquantized fused map, exactly like the frozen v5 policy.
            # Reloading stored component maps is already a documented M02 float16 approximation.
            j = reference.ids.index(common.ids[i])
            with Image.open(ref_dir / 'test_public' / f'{j:04d}.png') as im:
                published = cv2.resize(np.array(im), native.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            mask_pair = {'control': rule.apply(original_native, tau), 'candidate': published}
            members = ('all', 'regular' if common.ids[i].endswith('_regular.png') else 'shift')
            for sub in members:
                pro[sub].add(native.astype(np.float16).astype(np.float32), truth)
            for policy, mask in mask_pair.items():
                reject, label = bool(mask.any()), bool(common.labels[i])
                px = (np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth))
                im = (reject and label, reject and not label, not reject and label, not reject and not label)
                for sub in members:
                    counts[policy][sub] += (*px, *im)
                folder = output / policy / 'masks'
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(folder / f'{i:04d}.png')
        maps = {s: pro[s].curves((.05,), num_thresholds=512)[.05].au_pro for s in pro}
        rows[cat] = {}
        for policy in counts:
            rows[cat][policy] = {}
            for sub, count in counts[policy].items():
                tp, fp, fn, itp, ifp, ifn, itn = (int(v) for v in count)
                rows[cat][policy][sub] = {'segf1': 2 * tp / max(1, 2 * tp + fp + fn),
                    'aupro_005': maps[sub], 'classf1': 2 * itp / max(1, 2 * itp + ifp + ifn),
                    'normal_image_fpr': ifp / max(1, ifp + itn), 'pixel_counts': [tp, fp, fn], 'image_counts': [itp, ifp, ifn, itn]}
        audit[cat] = {'map_files_sha256': hashes, 'copied_maps_byte_identical': True,
                      'images': len(common.ids), 'threshold': tau, 'rule': rule.as_dict()}
        save_category_result(output, key, rows[cat], audit[cat])
        baseline.results.commit()
    row = {'status': 'completed', 'stage': payload['contract']['stage'], 'rows': rows, 'audit': audit,
           'seconds': time.perf_counter() - started, 'promotion': False, 'script_sha256': hash_file(__file__),
           'reservation_action': action}
    baseline.write_json(Path(directory) / 'result.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=256, timeout=2400, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / 'ledger.jsonl'
    if (output / 'result.json').is_file() and (output / 'status.json').is_file():
        existing = json.loads((output / 'status.json').read_text())
        if existing['status'] == 'completed':
            return existing
    status = {'status': 'running', 'phase': 'await_reference_screen', 'production_promotion': False}

    def persist():
        baseline.write_json(output / 'status.json', status)
        baseline.results.commit()

    try:
        reserve_call(ledger, account=1, action='composition-controller', hourly=rates['controller'],
                     seconds=2400, cap=payload['contract']['budget_usd'])
        persist()
        deadline = time.monotonic() + 1740
        while True:
            baseline.results.reload()
            statuses = [json.loads(Path('/results' + path + '/status.json').read_text())
                        for path in set(payload['references'].values())]
            if any(row['status'] == 'failed' for row in statuses):
                raise ValueError('released-reference pipeline failed')
            if all(row['status'] == 'completed' for row in statuses):
                break
            if time.monotonic() > deadline:
                raise TimeoutError('published-mask screen is not complete; composition was not evaluated')
            time.sleep(15)
        status['phase'] = 'compare_masks'
        persist()
        compare.remote(payload, directory, rates)
        status.update(status='completed', phase='mask_composition_results')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('composition uses colocated account-1 outputs')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/released-mask-composition-v1.json').read_text())
    references = {}
    for name in ('reference-launch.json', 'reference-screen-launch.json'):
        launch = json.loads((ROOT / name).read_text())
        for cat in launch['payload']['contract']['categories']:
            references[cat] = launch['remote_directory']
    payload = {'contract': cfg, 'references': references,
               'controls': {cat: json.loads((baseline.OUT / f'{cat}-evaluate.json').read_text())['identity'] for cat in cfg['categories']}}
    w = modal.Workspace.from_context()
    live = w.billing.rates()
    cpu, mem = float(live['cpu_hour_cost']), float(live['mem_gib_hour_cost'])
    rates = {'cpu': 4 * cpu + 16 * mem, 'controller': .125 * cpu + .25 * mem}
    directory = '/results/round2-mask-composition/' + fingerprint(payload)[:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'function_call_id': call.object_id,
                               'contract': cfg, 'rates': rates})
    print(json.dumps({'directory': directory, 'call_id': call.object_id, 'cap_usd': .1}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    for name in ('status', 'result'):
        try:
            raw = b''.join(baseline.results.read_file(launch['remote_directory'] + '/' + name + '.json'))
        except FileNotFoundError:
            continue
        baseline.write_json(ROOT / 'mask-composition' / f'{name}.json', json.loads(raw))
    raw = b''.join(baseline.results.read_file(launch['remote_directory'] + '/ledger.jsonl'))
    (baseline.REPO / 'artifacts/modal/round2-mask-composition-ledger.jsonl').write_bytes(raw)
    print((ROOT / 'mask-composition/status.json').read_text())
