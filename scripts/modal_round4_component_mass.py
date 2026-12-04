"""R26: normal-only component-mass calibration with unchanged R20 score maps."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import verified
from modal_round4_common import (
    attempt,
    make_payload,
    normal_suppliers,
    pixel_image_counts,
    reserve_slots,
    summarize_counts,
)

app = modal.App('mvi-round4-component-mass', image=baseline.image)
STUDY = 'round4-component-mass'
ROOT = baseline.REPO / 'reports/studies/modal' / STUDY


def normal_compute(cat, payload, directory):
    import cv2
    import numpy as np
    from modal_component_mass import component_evidence, filter_components

    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import MaskRule

    cv2.setNumThreads(4)
    _, rows, calibration = normal_suppliers(cat, payload)
    rule = MaskRule(**calibration['rule'])
    tau = calibration['thresholds']['bounded']
    values = []
    for i, row in enumerate(rows):
        size = tuple(row['native'])
        native = postprocess_map(row['bounded'], input_size=size, native_size=size, sigma=0.)
        score = rule.work_map(native)
        mask = rule.apply(native, tau)
        small = rule.work_map(mask.astype(np.float32)) > .5
        _, masses = component_evidence(score, small, tau)
        values.append({'id': row['id'], 'role': 'calibration' if i % 2 == 0 else 'holdout',
                       'maximum_component_mass': float(masses.max()), 'control_reject': bool(mask.any()),
                       'score': score, 'small_mask': small})
    cutoff = max(v['maximum_component_mass'] for v in values if v['role'] == 'calibration')
    held_control = held_candidate = 0
    subset_pass = True
    for row in values:
        candidate, _ = filter_components(row['score'], row['small_mask'], tau, cutoff)
        subset_pass &= not bool(np.any(candidate & ~row['small_mask']))
        row['candidate_reject'] = bool(candidate.any())
        if row['role'] == 'holdout':
            held_control += int(row['control_reject'])
            held_candidate += int(row['candidate_reject'])
        del row['score'], row['small_mask']
    ncal = sum(v['role'] == 'calibration' for v in values)
    nhold = len(values) - ncal
    result = {'status': 'completed', 'passed': subset_pass and nhold >= 9 and held_candidate <= held_control,
              'cutoff': cutoff, 'pixel_threshold': tau, 'rule': calibration['rule'], 'records': values,
              'calibration_originals': ncal, 'holdout_originals': nhold,
              'holdout_normal_image_fpr': {'control': held_control / nhold, 'candidate': held_candidate / nhold},
              'finite_sample_resolution': 1 / (ncal + 1),
              'scope': 'Normal structural/finite/subset gate, no IID or illumination-shift FPR guarantee; no public GT',
              'test_images_opened': 0}
    baseline.write_json(Path(directory) / cat / 'normal.json', result)
    baseline.results.commit()
    return {'passed': result['passed']}


def public_compute(cat, payload, directory):
    import cv2
    import numpy as np
    from modal_component_mass import filter_components
    from PIL import Image

    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import MaskRule
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    cfg = payload['contract']
    if not all(json.loads((Path(directory) / c / 'normal.json').read_text())['passed'] for c in cfg['categories']):
        raise ValueError('all normal gates required before public scoring')
    normal = json.loads((Path(directory) / cat / 'normal.json').read_text())
    rule, tau = MaskRule(**normal['rule']), normal['pixel_threshold']
    base = Path('/results' + payload['reference_directory'])
    if hash_file(base / 'result.json') != payload['reference_sha256']:
        raise ValueError('R20 result changed')
    source = json.loads((base / cat / 'evaluation.json').read_text())
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    counts = {n: {s: np.zeros(7, np.int64) for s in ('all', 'regular', 'shift')} for n in ('control', 'candidate')}
    paired, subset_pass = [], True
    for i, row in enumerate(source['records']):
        path = base / row['path']
        if hash_file(path) != row['sha256'] or not verified(path, row['key']):
            raise ValueError('unchanged score map SHA failed')
        with np.load(path, allow_pickle=False) as z:
            score = z['bounded'].copy()
        size = tuple(row['native'])
        native = postprocess_map(score, input_size=size, native_size=size, sigma=0.)
        control = rule.apply(native, tau)
        small = rule.work_map(control.astype(np.float32)) > .5
        kept, _ = filter_components(rule.work_map(native), small, tau, normal['cutoff'])
        candidate = rule.to_native(kept, native.shape)
        subset_pass &= not bool(np.any(candidate & ~control))
        if row['mask']:
            if hash_file(row['mask']) != expected[row['id']]['mask_sha256']:
                raise ValueError('GT changed')
            with Image.open(row['mask']) as image:
                truth = np.asarray(image.convert('L')) > 0
        else:
            truth = np.zeros(native.shape, bool)
        image_counts = []
        for name, binary in (('control', control), ('candidate', candidate)):
            vals = pixel_image_counts(binary, truth, row['label'])
            image_counts.append(vals.tolist())
            for subset in ('all', 'regular' if row['id'].endswith('_regular.png') else 'shift'):
                counts[name][subset] += vals
        paired.append(image_counts)
        if i % 40 == 0:
            print(f'{cat}: normal-calibrated component gate {i + 1}/{len(source["records"])}', flush=True)
    metrics = {n: {s: summarize_counts(v) for s, v in groups.items()} for n, groups in counts.items()}
    reference = payload['reference']['categories'][cat]['masks']['bounded']
    exact = all(metrics['control'][s]['pixel_counts'] == reference[s]['pixel_counts']
                and metrics['control'][s]['image_counts'] == reference[s]['image_counts'] for s in reference)
    if not subset_pass or not exact:
        raise ValueError('mask subset or exact frozen-count replay failed')
    result = {'status': 'completed', 'rows': metrics, 'control_counts_exact': exact, 'candidate_subset': subset_pass,
              'score_maps_unchanged_sha_verified': True, 'aupro_005': payload['reference']['categories'][cat]['aupro_005']['bounded'],
              'paired_counts': {'ids': [r['id'] for r in source['records']], 'labels': [r['label'] for r in source['records']], 'counts': paired}}
    baseline.write_json(Path(directory) / cat / 'evaluation.json', result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-normal', 300, hourly, lambda: normal_compute(cat, payload, directory))


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-public', 600, hourly, lambda: public_compute(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=12000, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    cfg, folder = payload['contract'], Path(directory)
    slots = [('controller', 12000, rates['controller'])]
    slots += [(c + '-normal', 300, rates['cpu']) for c in cfg['categories']]
    slots += [(c + '-public', 600, rates['cpu']) for c in cfg['categories']]
    reserve_slots(payload, directory, slots)
    status, calls = {'status': 'running', 'phase': 'normal'}, {}

    def batch(fn, phase):
        status['phase'] = phase
        invocations = {c: fn.spawn(c, payload, directory, rates['cpu']) for c in cfg['categories']}
        calls.update({c + '-' + phase: call.object_id for c, call in invocations.items()})
        baseline.write_json(folder / 'status.json', status)
        baseline.write_json(folder / 'calls.json', calls)
        baseline.results.commit()
        rows, errors = {}, []
        for c, call in invocations.items():
            try:
                rows[c] = call.get()
            except Exception as exc:
                errors.append(c + ': ' + str(exc)[:250])
        baseline.results.reload()
        if errors:
            raise RuntimeError('; '.join(errors))
        return rows

    try:
        normals = batch(normal, 'normal')
        if not all(r['passed'] for r in normals.values()):
            status.update(status='completed', phase='stopped_normal_gate')
        else:
            rows = batch(public, 'public')
            from modal_mask_statistics import paired_object_bootstrap

            bootstrap = paired_object_bootstrap({c: r['paired_counts'] for c, r in rows.items()}, resamples=10000, seed=20261204)
            delta = {m: sum(r['rows']['candidate']['all'][m] - r['rows']['control']['all'][m] for r in rows.values()) / len(rows)
                     for m in ('segf1', 'classf1', 'normal_image_fpr')}
            worst = min(r['rows']['candidate']['all']['segf1'] - r['rows']['control']['all']['segf1'] for r in rows.values())
            checks = {'macro_segf1': delta['segf1'] >= .01, 'worst_category': worst >= -.03, 'classf1': delta['classf1'] >= 0,
                      'normal_image_fpr': delta['normal_image_fpr'] <= -.10,
                      'paired_ci': bootstrap['macro_segf1_delta_ci95'][0] > 0}
            checks['regular_shift'] = all(sum(r['rows']['candidate'][s]['segf1'] - r['rows']['control'][s]['segf1'] for r in rows.values()) >= 0 for s in ('regular', 'shift'))
            result = {'status': 'completed', 'categories': rows, 'macro_deltas': delta, 'worst_segf1_delta': worst,
                      'bootstrap': bootstrap, 'checks': checks, 'passed': all(checks.values()), 'production_promotion': False}
            baseline.write_json(folder / 'result.json', result)
            status.update(status='completed', phase='result', passed=result['passed'])
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1200])
    baseline.write_json(folder / 'status.json', status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    names = ['modal_round4_component_mass.py', 'modal_component_mass.py', 'modal_round4_common.py',
             'modal_mask_statistics.py', 'ad2_e21_fusion.py']
    payload, rates, audit = make_payload(STUDY, names)
    planned = 8 * rates['cpu'] * 960 / 3600 + rates['controller'] * 12030 / 3600
    if planned > .8 or (ROOT / 'launch.json').exists():
        raise ValueError('cap exceeded or launch exists')
    directory = '/results/' + STUDY + '/' + payload['identity'][:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': call.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'budget_guard': audit})
    print(json.dumps({'call_id': call.object_id, 'cap_usd': .8, 'planned_usd': planned}))
