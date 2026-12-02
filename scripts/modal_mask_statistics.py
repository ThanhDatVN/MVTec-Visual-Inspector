"""Paired, capture-grouped uncertainty for a fixed binary-mask comparison."""

from __future__ import annotations

import re

import numpy as np


def f1(counts):
    tp, fp, fn = np.moveaxis(np.asarray(counts)[..., :3], -1, 0)
    return np.divide(2. * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0)


def object_groups(ids, labels):
    groups = []
    for identity, label in zip(ids, labels):
        parts = identity.split('/')
        match = re.fullmatch(r'(\d+)_.+\.png', parts[-1])
        if not match or parts[-2] not in ('good', 'bad') or (parts[-2] == 'bad') != bool(label):
            raise ValueError('unexpected AD2 object identity or label')
        groups.append(f'{parts[-2]}/{match.group(1)}')
    if len(ids) != len(labels) or len(ids) != len(set(ids)):
        raise ValueError('duplicate or unaligned image identities')
    return groups


def paired_object_bootstrap(categories, *, resamples=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    per_category, distributions = {}, []
    for category in sorted(categories):
        row = categories[category]
        counts = np.asarray(row['counts'], dtype=np.int64)
        groups = np.asarray(object_groups(row['ids'], row['labels']))
        if counts.shape != (len(groups), 2, 7) or np.any(counts < 0):
            raise ValueError('invalid paired pixel/image counts')
        labels = np.asarray(row['labels'])
        samples = np.zeros((resamples, 2, 7), dtype=np.int64)
        object_counts = {}
        for label in (0, 1):
            keys = sorted(set(groups[labels == label]))
            if len(keys) < 2:
                raise ValueError('insufficient original objects for stratified uncertainty')
            grouped = np.stack([counts[groups == key].sum(0) for key in keys])
            indices = rng.integers(len(keys), size=(resamples, len(keys)))
            samples += grouped[indices].sum(1)
            object_counts[str(label)] = len(keys)
        seg = f1(samples[..., :3])
        cls = f1(samples[..., 3:6])
        delta = seg[:, 1] - seg[:, 0]
        distributions.append(np.stack([delta, cls[:, 1] - cls[:, 0]], axis=1))
        point = counts.sum(0)
        per_category[category] = {'segf1_delta': float(f1(point[1]) - f1(point[0])),
                                  'segf1_delta_ci95': np.quantile(delta, [.025, .975]).tolist(),
                                  'objects_by_label': object_counts}
    macro = np.stack(distributions).mean(0)
    return {'resamples': resamples, 'seed': seed, 'unit': 'original object, all captures together',
            'stratification': 'normal/anomalous objects within category',
            'macro_segf1_delta_ci95': np.quantile(macro[:, 0], [.025, .975]).tolist(),
            'macro_classf1_delta_ci95': np.quantile(macro[:, 1], [.025, .975]).tolist(),
            'categories': per_category, 'interpretation': 'development percentile intervals; category intervals descriptive'}
