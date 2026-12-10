"""CPU-only follow-up of the existing v6 map/mask composition; never refits a head."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint

app = modal.App('mvi-head-hybrid-followup', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal'
PROTOCOL = baseline.REPO / 'configs/experiments/modal/head-hybrid-followup-v1.json'
LAUNCH = ROOT / 'head-hybrid-launch.json'


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def evaluate_composition(payload: dict, output_directory: str) -> dict:
    import hashlib
    import shutil
    import time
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
    cv2.setNumThreads(4)
    started = time.perf_counter()
    contract = payload['contract']
    cat = contract['category']
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    baseline.write_json(output / 'protocol.json', payload)
    base, manifest, identity, directory = baseline.remote_paths(cat)
    if identity != payload['baseline_identity']:
        raise ValueError('component identity differs from the frozen cache pilot')
    scored = json.loads((directory / 'scored.json').read_text())
    for method in ('tiled_knn', 'patchcore'):
        for split in ('validation', 'test_public'):
            for suffix in ('maps.npz', 'predictions.json'):
                name = f'{method}/{split}.{suffix}'
                if hash_file(directory / name) != scored['files'][name]:
                    raise ValueError('full-bank component predictions changed')

    vals = [SplitPredictions.load(directory / method, 'validation', root=base / 'data')
            for method in ('tiled_knn', 'patchcore')]
    sigmas = tuple(float(manifest['reference'][method]['spec']['evaluation']['smoothing_sigma'])
                   for method in ('tiled_knn', 'patchcore'))
    scales = [p95(val, sigma) for val, sigma in zip(vals, sigmas)]

    def fused(splits):
        if splits[0].ids != splits[1].ids or splits[0].native_sizes != splits[1].native_sizes:
            raise ValueError('component image alignment mismatch')
        maps = [np.maximum(quarter(a) / scales[0], quarter(b) / scales[1])
                for a, b in zip(*(s.native_maps(sg) for s, sg in zip(splits, sigmas)))]
        return replace(splits[0], raw_maps=maps, input_sizes=list(splits[0].native_sizes),
                       scores=np.array([float(m.max()) for m in maps]))

    name, gains, rule = mask_policy(load_config(contract['mask_recipe']))
    val = fused(vals)
    lo, hi = val.raw_range()
    tau = validation_thresholds(val.native_maps(0.), lo, hi, gains=gains)[name]
    # Freeze normal-only thresholds and the old submission policy before opening public test maps.
    baseline.write_json(output / 'mask-policy.json', {'threshold': name, 'tau': tau,
                        'mask_rule': rule.as_dict(), 'component_p95': scales})
    tests = [SplitPredictions.load(directory / method, 'test_public', root=base / 'data')
             for method in ('tiled_knn', 'patchcore')]
    predictions = {'max-rule': fused(tests)}
    source_records = {}
    for candidate in ('cnn5', 'cnn2'):
        source = Path('/results' + payload['heads'][candidate]['remote_directory'])
        trained = json.loads((source / 'trained-heads.json').read_text())
        if trained['cache_key'] != payload['cache_key']:
            raise ValueError('head was fitted on a different feature cache')
        for head in ('lr2', candidate):
            if hash_file(source / f'{head}-weights.npz') != trained['heads'][head]['weights_sha256']:
                raise ValueError('fitted head checksum changed')
            if head == 'lr2' and head in source_records and source_records[head] != trained['heads'][head]['weights_sha256']:
                raise ValueError('the two trials do not have an identical LR2 control')
            source_records[head] = trained['heads'][head]['weights_sha256']
            predictions[head] = SplitPredictions.load(source / head, 'test_public', root=base / 'data')

    ids = sorted(predictions['max-rule'].ids)
    aligned = {}
    for head, split in predictions.items():
        if len(set(split.ids)) != len(ids) or set(split.ids) != set(ids):
            raise ValueError('head and rule image IDs differ')
        order = [split.ids.index(i) for i in ids]
        aligned[head] = replace(split, ids=ids, labels=split.labels[order],
            defect_types=[split.defect_types[i] for i in order], scores=split.scores[order],
            raw_maps=[split.raw_maps[i] for i in order], input_sizes=[split.input_sizes[i] for i in order],
            native_sizes=[split.native_sizes[i] for i in order], mask_paths=[split.mask_paths[i] for i in order])
    control = aligned['max-rule']
    for head, split in aligned.items():
        if split.native_sizes != control.native_sizes or not np.array_equal(split.labels, control.labels):
            raise ValueError(f'{head}: incompatible native dimensions or labels')
    subsets = ('all', 'regular', 'shift')
    counts = {sub: np.zeros(7, dtype=np.int64) for sub in subsets}  # pixel TP/FP/FN, image TP/FP/FN/TN
    rate = min(1., 2_000_000 / sum(w * h for w, h in control.native_sizes))
    pro = {head: {sub: PROAccumulator(negative_rate=rate, seed=0) for sub in subsets} for head in aligned}
    maps = {head: iter(split.native_maps(0.)) for head, split in aligned.items()}
    sha = {head: hashlib.sha256() for head in aligned}
    per_image = []
    for i, truth in enumerate(control.masks()):
        native = {head: next(generator) for head, generator in maps.items()}
        mask = rule.apply(native['max-rule'], tau)
        target = output / 'masks/max-rule' / f'{i:03d}.png'
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(target)
        mask_hash = hash_file(target)
        for head in aligned:
            copied = output / 'masks' / head / target.name
            if head != 'max-rule':
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target, copied)
            if hash_file(copied) != mask_hash:
                raise ValueError('hybrid export changed a copied mask')
            sha[head].update(ids[i].encode() + bytes.fromhex(mask_hash))
        label, reject = bool(control.labels[i]), bool(mask.any())
        px = (int(np.sum(mask & truth)), int(np.sum(mask & ~truth)), int(np.sum(~mask & truth)))
        im = (int(reject and label), int(reject and not label), int(not reject and label), int(not reject and not label))
        members = ('all', 'regular' if ids[i].endswith('_regular.png') else 'shift')
        for sub in members:
            counts[sub] += (*px, *im)
            for head in aligned:
                # The actual submission stores the upsampled native map in float16.
                pro[head][sub].add(native[head].astype(np.float16).astype(np.float32), truth)
        per_image.append({'id': ids[i], 'label': int(label), 'pixel_counts': px,
                          'rejected': reject, 'mask_sha256': mask_hash})

    def f1(tp, fp, fn):
        return 2 * tp / max(1, 2 * tp + fp + fn)

    masks = {}
    for sub in subsets:
        tp, fp, fn, itp, ifp, ifn, itn = (int(v) for v in counts[sub])
        masks[sub] = {'segf1': f1(tp, fp, fn), 'classf1': f1(itp, ifp, ifn),
                      'normal_image_fpr': ifp / max(1, ifp + itn),
                      'pixel_counts': {'tp': tp, 'fp': fp, 'fn': fn},
                      'image_counts': {'tp': itp, 'fp': ifp, 'fn': ifn, 'tn': itn}}
    rows = {head: {sub: {'aupro_005': pro[head][sub].curves((.05,), num_thresholds=512)[.05].au_pro,
                         **masks[sub]} for sub in subsets} for head in aligned}
    hashes = {head: digest.hexdigest() for head, digest in sha.items()}
    result = {'status': 'completed', 'category': cat, 'stage': contract['stage'],
              'contract': contract, 'rows': rows, 'mask_hashes': hashes,
              'all_copied_masks_byte_identical': len(set(hashes.values())) == 1,
              'head_weight_hashes': source_records, 'component_p95': scales, 'mask_threshold': tau,
              'seconds': time.perf_counter() - started, 'accuracy_improvement_established': False,
              'production_promotion': False, 'script_sha256': hash_file(__file__)}
    baseline.write_json(output / 'mask-audit.json', {'images': per_image})
    baseline.write_json(output / 'result.json', result)
    baseline.results.commit()
    return result


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('the colocated composition follow-up is assigned to account 1')
    contract = json.loads(PROTOCOL.read_text())
    cache = json.loads((ROOT / 'head-cache-launch.json').read_text())['payload']
    payload = {'contract': contract, 'baseline_identity': cache['baseline_identity'],
               'cache_key': json.loads((ROOT / 'head-pilot/result.json').read_text())['cache_key'],
               'heads': {c: json.loads((ROOT / n).read_text()) for c, n in (
                   ('cnn5', 'head-experiment-launch.json'), ('cnn2', 'head-cnn2-launch.json'))}}
    ledger = baseline.REPO / 'artifacts/modal/head-hybrid-ledger.jsonl'
    live = modal.Workspace.from_context().billing.rates()
    hourly = 4 * float(live['cpu_hour_cost']) + 16 * float(live['mem_gib_hour_cost'])
    existing = sum(json.loads(line)['reserved_usd'] for path in ledger.parent.glob('head-*-ledger.jsonl')
                   for line in path.read_text().splitlines())
    if existing + hourly * 630 / 3600 > contract['budget']['combined_pilot_usd']:
        raise ValueError('combined head pilot budget exhausted; no compute launched')
    baseline.reserve(ledger, category=contract['category'], action='hybrid-followup',
                     hourly=hourly, seconds=600, cap=contract['budget']['cpu_usd'])
    run_id = fingerprint({'payload': payload, 'script': Path(__file__).read_text()})[:20]
    output = '/results/head-hybrid-followup/' + run_id
    call = evaluate_composition.spawn(payload, output)
    baseline.write_json(LAUNCH, {'remote_directory': output.removeprefix('/results'),
                               'function_call_id': call.object_id, 'contract': contract})
    print(json.dumps({'output': output, 'function_call_id': call.object_id}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    for name in ('result', 'mask-policy', 'mask-audit'):
        raw = b''.join(baseline.results.read_file(launch['remote_directory'] + '/' + name + '.json'))
        baseline.write_json(ROOT / 'head-hybrid' / f'{name}.json', json.loads(raw))
    print('Collected hybrid composition follow-up metadata')
