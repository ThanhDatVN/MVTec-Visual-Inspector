"""Torch-free safeguards for the component-preserving mask experiment."""

from __future__ import annotations


def normal_gate(rows, cfg):
    if set(rows) != set(cfg['categories']):
        raise ValueError('all registered category normal receipts are required')
    checks = {}
    for cat, row in rows.items():
        if row['pixels'] <= 0 or row['images'] <= 0:
            raise ValueError('empty normal calibration set')
        delta = (row['candidate_fp_pixels'] - row['control_fp_pixels']) / row['pixels']
        checks[cat] = {'pixel_fpr_increase': delta,
                       'passed': delta <= cfg['normal_gate']['maximum_category_pixel_fpr_increase']
                       and row['image_decisions_identical'] and row['control_mask_subset_of_candidate']}
    return {'passed': all(r['passed'] for r in checks.values()), 'categories': checks}


def metrics(counts, aupro):
    tp, fp, fn, itp, ifp, ifn, itn = (int(v) for v in counts)
    return {'segf1': 2 * tp / max(1, 2 * tp + fp + fn), 'classf1': 2 * itp / max(1, 2 * itp + ifp + ifn),
            'aupro_005': aupro, 'normal_image_fpr': ifp / max(1, ifp + itn),
            'pixel_counts': [tp, fp, fn], 'image_counts': [itp, ifp, ifn, itn]}


def decision(result, cfg):
    categories = result['categories']
    means = {arm: {metric: sum(r['rows'][arm]['all'][metric] for r in categories.values()) / len(categories)
                   for metric in ('segf1', 'classf1', 'aupro_005')} for arm in ('control', 'candidate')}
    delta = {metric: means['candidate'][metric] - means['control'][metric] for metric in means['control']}
    per_category = {c: r['rows']['candidate']['all']['segf1'] - r['rows']['control']['all']['segf1'] for c, r in categories.items()}
    rules = cfg['decision']
    checks = {'all_categories': set(categories) == set(cfg['categories']),
              'normal_gate': result['normal_gate']['passed'],
              'macro_segf1': delta['segf1'] >= rules['macro_segf1_delta_min'],
              'worst_category': min(per_category.values()) >= rules['worst_category_segf1_delta_min'],
              'macro_classf1': delta['classf1'] >= rules['macro_classf1_delta_min'],
              'image_decisions_identical': all(r['audit']['image_decisions_identical'] for r in categories.values()),
              'maps_byte_identical': all(r['audit']['maps_byte_identical'] for r in categories.values()),
              'control_counts_exact': all(r['audit']['control_counts_exact'] for r in categories.values()),
              'paired_ci': result['bootstrap']['macro_segf1_delta_ci95'][0] > 0}
    return {'means': means, 'macro_deltas': delta, 'per_category_segf1_deltas': per_category,
            'checks': checks, 'passes_development_screen': all(checks.values())}
