"""Torch-free crop, synthesis and calibration rules for trained residual pilots."""

from __future__ import annotations

from modal_head_common import fingerprint


def chosen_windows(height, width, identity, limit=1):
    from modal_vector_residual_model import windows

    plan = windows(height, width)
    order = sorted(range(len(plan)), key=lambda i: fingerprint({'id': identity, 'window': i, 'seed': 0}))
    return [plan[i] for i in order[:limit]]


def records(partitions):
    rows = []
    for role in ('head_train', 'head_holdout'):
        kinds = ('normal', 'gain', 'stable0', 'stable1', 'stable2') if role == 'head_train' else ('normal', 'gain', 'stable0', 'ring')
        for identity in partitions[role]:
            if '/train/good/' not in identity or identity in partitions['bank']:
                raise ValueError('head source is not disjoint training-normal data')
            rows.extend({'id': identity, 'role': role, 'kind': kind} for kind in kinds)
    return rows


def derivative(image, category, identity, kind):
    import cv2
    import numpy as np

    from inspector.data.synthetic_defects import synthetic_defect, synthetic_rng

    rng = synthetic_rng(0, category, identity, 100 if kind == 'gain' else 200, version='r4-fit-v1')
    if kind == 'normal':
        return image.copy(), np.zeros(image.shape[:2], dtype=bool)
    if kind == 'gain':
        return np.rint(np.clip(image.astype(np.float32) * rng.uniform(.9, 1.1), 0, 255)).astype(np.uint8), np.zeros(image.shape[:2], bool)
    if kind.startswith('stable'):
        return synthetic_defect(image, synthetic_rng(0, category, identity, int(kind[-1]), version='2'))
    if kind != 'ring':
        raise ValueError('unknown frozen synthetic family')
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    center = (int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 4, 3 * h // 4)))
    axes = tuple(int(v) for v in rng.integers(20, 81, size=2))
    cv2.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, int(rng.integers(2, 6)))
    mask = mask.astype(bool)
    sign = -1 if float(image[mask].mean()) > 127 else 1
    out = image.astype(np.int16)
    out[mask] += sign * 32
    out = np.clip(out, 0, 255).astype(np.uint8)
    mask &= np.any(out != image, axis=2)
    return out, mask


def above_counts(values, thresholds):
    import numpy as np

    bins = np.bincount(np.searchsorted(thresholds, np.asarray(values).ravel(), side='left'), minlength=len(thresholds) + 1)
    return np.cumsum(bins[::-1])[::-1][1:]


def calibrate(normal_rows, synthetic_rows, cfg):
    import numpy as np

    thresholds = cfg['thresholds']
    n = len(thresholds)
    by_original = {}
    families = {}
    for row in normal_rows:
        flags = np.asarray(row['above']) > 0
        by_original[row['id']] = by_original.get(row['id'], np.zeros(n, bool)) | flags
        group = families.setdefault(row['family'], {'fp': np.zeros(n, np.int64), 'pixels': 0, 'flags': []})
        group['fp'] += row['above']
        group['pixels'] += row['pixels']
        group['flags'].append(flags)
    image_fpr = np.mean(list(by_original.values()), axis=0)
    pixel_fpr = np.zeros(n)
    for group in families.values():
        image_fpr = np.maximum(image_fpr, np.mean(group['flags'], axis=0))
        pixel_fpr = np.maximum(pixel_fpr, group['fp'] / group['pixels'])
    f1s = []
    for family in ('stable', 'ring'):
        rows = [r for r in synthetic_rows if r['family'] == family]
        if not rows:
            raise ValueError('both held-out synthetic families are required')
        tp = np.sum([r['tp'] for r in rows], axis=0)
        fp = np.sum([r['fp'] for r in rows], axis=0)
        positives = sum(r['positives'] for r in rows)
        f1s.append(2 * tp / np.maximum(1, tp + fp + positives))
    worst, mean = np.min(f1s, axis=0), np.mean(f1s, axis=0)
    feasible = (image_fpr <= cfg['normal_image_fpr_max']) & (pixel_fpr <= cfg['normal_pixel_fpr_max'])
    choices = [(float(worst[i]), float(mean[i]), float(t), i) for i, t in enumerate(thresholds) if feasible[i]]
    if not choices:
        return {'passed': False, 'reason': 'no_normal_feasible_threshold', 'threshold': None}
    score, avg, threshold, index = max(choices)
    return {'passed': score >= cfg['minimum_worst_family_synthetic_f1'],
            'reason': 'passed' if score >= cfg['minimum_worst_family_synthetic_f1'] else 'weak_heldout_family',
            'threshold': threshold, 'worst_family_f1': score, 'mean_family_f1': avg,
            'normal_image_fpr': float(image_fpr[index]), 'normal_pixel_fpr': float(pixel_fpr[index]),
            'normal_originals': len(by_original), 'threshold_source': 'normal and original-separated synthetic holdout only'}
