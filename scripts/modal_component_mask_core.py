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
