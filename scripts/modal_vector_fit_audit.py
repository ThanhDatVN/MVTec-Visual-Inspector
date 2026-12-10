"""Local consistency audit of collected fitted-pilot provenance and curves."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from modal_vector_fit_common import calibrate, records

ROOT = Path('reports/studies/modal/vector-residual-fit')


def read(path):
    return json.loads(path.read_text())


def main():
    launch = read(ROOT / 'launch.json')
    payload, categories = launch['payload'], {}
    for name, expected in payload['worker_sources'].items():
        if hashlib.sha256((Path('scripts') / name).read_bytes()).hexdigest() != expected:
            raise ValueError('registered source changed: ' + name)
    for cat, groups in payload['partitions'].items():
        sets = [set(v) for v in groups.values()]
        if len(set.union(*sets)) != 96 or sum(map(len, sets)) != 96 or any('/train/good/' not in i for i in set.union(*sets)):
            raise ValueError('original roles overlap or include non-normal sources')
        folder = ROOT / cat
        if not (folder / 'cache.json').exists():
            continue
        cache = read(folder / 'cache.json')
        expected = records(groups)
        observed = [{k: r[k] for k in ('id', 'kind', 'role')} for r in cache['records']]
        if observed != expected or cache['source_roles'] != groups or len(observed) != 224:
            raise ValueError('cached original/derivative provenance differs')
        bank = read(folder / 'bank-metadata.json')
        if bank['source_ids'] != groups['bank'] or bank['sha256'] != cache['bank_sha256'] or bank['rows_per_layer'] != [10000] * 4 or bank['dimensions'] != 1280:
            raise ValueError('full-dimensional normal-bank receipt differs')
        if len(cache['nn_relative_rms']) != 4 or max(cache['nn_relative_rms']) > 1e-4 or cache['test_features_opened']:
            raise ValueError('bank replay or source isolation failed')
        row = {'cache_records': len(observed), 'bank_rows': bank['rows_per_layer'],
               'nn_relative_rms': cache['nn_relative_rms'], 'head_holdout_originals': 16,
               'cache_peak_vram_gib': cache['peak_vram_gib']}
        if (folder / 'fitted-weights.json').exists():
            fitted = read(folder / 'fitted-weights.json')
            if fitted['statistics_source_ids'] != groups['head_train'] or fitted['bank_sha256'] != cache['bank_sha256'] or fitted['optimizer_steps'] != 1000:
                raise ValueError('fitted model provenance differs')
            row['optimizer_steps_per_head'] = fitted['optimizer_steps']
        training = ROOT / f'{cat}-train.json'
        if training.exists():
            fit = read(training)
            row['calibration'] = {}
            for name in ('scalar', 'vector'):
                curves = read(folder / f'{name}-calibration-curves.json')
                result = calibrate(curves['normal'], curves['synthetic'], payload['contract']['calibration'])
                if result != fit['calibration'][name]:
                    raise ValueError('collected curves do not reproduce frozen calibration')
                unconstrained = calibrate(curves['normal'], curves['synthetic'], {
                    **payload['contract']['calibration'], 'normal_image_fpr_max': 1., 'normal_pixel_fpr_max': 1.})
                normal_groups = {}
                for entry in curves['normal']:
                    source = 'validation' if '/validation/' in entry['id'] else 'holdout'
                    group = normal_groups.setdefault(source + '/' + entry['family'], {'images': 0, 'false_positive_images_at_095': 0,
                                                                                     'false_positive_pixels_at_095': 0, 'pixels': 0})
                    group['images'] += 1
                    group['false_positive_images_at_095'] += int(entry['above'][-1] > 0)
                    group['false_positive_pixels_at_095'] += entry['above'][-1]
                    group['pixels'] += entry['pixels']
                families = {}
                if result['threshold'] is not None:
                    index = payload['contract']['calibration']['thresholds'].index(result['threshold'])
                    for family in ('stable', 'ring'):
                        members = [r for r in curves['synthetic'] if r['family'] == family]
                        if {r['id'] for r in members} != set(groups['head_holdout']):
                            raise ValueError('calibration family original identity differs')
                        tp, fp = (sum(r[k][index] for r in members) for k in ('tp', 'fp'))
                        positives = sum(r['positives'] for r in members)
                        families[family] = {'tp': tp, 'fp': fp, 'positive_pixels': positives,
                                            'f1': 2 * tp / max(1, tp + fp + positives)}
                row['calibration'][name] = {'frozen_selection_reproduced': True, 'families_at_selected_threshold': families,
                                            'diagnostic_without_normal_constraints': unconstrained,
                                            'normal_groups_at_max_registered_threshold': normal_groups,
                                            'diagnostic_is_not_an_approved_operating_point': True}
            row['calibration_passed'] = fit['calibration_passed']
            if not fit['calibration_passed'] and (ROOT / f'{cat}-infer.json').exists():
                raise ValueError('public features were opened after calibration failure')
        evaluation = ROOT / f'{cat}-evaluate.json'
        if evaluation.exists():
            scored = read(evaluation)
            for variant, arm in enumerate(('scalar', 'vector')):
                counts = np.asarray(scored['paired_vs_scalar']['counts'], dtype=np.int64)
                summed = counts[:, variant].sum(0).tolist()
                metric = scored['rows'][arm]['all']
                if summed != metric['pixel_counts'] + metric['image_counts']:
                    raise ValueError('per-image counts do not reproduce primary mask totals')
            row['native_pngs_checked_by_cpu_evaluator'] = scored['native_pngs_checked']
        categories[cat] = row
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in ROOT.rglob('*.json') if p.name not in ('artifact-audit.json', 'summary.json', 'local-validation.json')}
    receipt = {'status': 'passed', 'scope': 'local source/provenance/curve/count consistency; binary model artifacts remain private',
               'categories': categories, 'metadata_sha256': hashes,
               'original_roles_disjoint': True, 'all_worker_source_hashes_match_launch': True}
    (ROOT / 'artifact-audit.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({'status': receipt['status'], 'categories': categories}, indent=2))


if __name__ == '__main__':
    main()
