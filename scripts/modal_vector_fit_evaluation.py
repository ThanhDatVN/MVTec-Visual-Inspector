"""Read submitted PNGs, calculate mask metrics and paired object uncertainty."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def evaluate(cat, payload, directory):
    import cv2
    from modal_component_mask_core import metrics
    from modal_head_common import verified
    from modal_mask_statistics import paired_object_bootstrap
    from modal_pilot import data
    from modal_vector_fit_features import load_arrays
    from PIL import Image

    from inspector.metrics.aupro import PROAccumulator
    from inspector.utils.hashing import hash_file

    cv2.setNumThreads(4)
    data.reload()
    folder = Path(directory) / cat
    inference = json.loads((folder / 'public-inference.json').read_text())
    records = inference['records']
    ids, labels = [r['id'] for r in records], [int(r['label']) for r in records]
    anchor = payload['anchor_counts'][cat]
    if set(ids) != set(anchor['ids']) or len(ids) != len(set(ids)):
        raise ValueError('learned-head and M02 image IDs differ')
    anchor_indices = {identity: i for i, identity in enumerate(anchor['ids'])}
    pixels = 0
    for i, _row in enumerate(records):
        with Image.open(folder / 'public-masks/scalar' / f'{i:04d}.png') as image:
            pixels += image.width * image.height
    rate = min(1., 2000000 / pixels)
    totals = {name: {s: np.zeros(7, dtype=np.int64) for s in ('all', 'regular', 'shift')} for name in ('scalar', 'vector')}
    pro = {name: {s: PROAccumulator(negative_rate=rate, seed=0) for s in ('all', 'regular', 'shift')} for name in totals}
    paired_scalar, paired_anchor, hashes = [], [], {}
    for i, row in enumerate(records):
        path = folder / row['checkpoint']
        if not verified(path, row['key']) or hash_file(path) != row['sha256']:
            raise ValueError('frozen public prediction checkpoint changed')
        arrays = load_arrays(path)
        shape = arrays['scalar_mask'].shape
        if row['mask']:
            with Image.open(row['mask']) as im:
                truth = np.asarray(im.convert('L')) > 0
        else:
            truth = np.zeros(shape, dtype=bool)
        values = []
        for name in totals:
            png = folder / 'public-masks' / name / f'{i:04d}.png'
            with Image.open(png) as im:
                pixels_raw = np.asarray(im)
            mask = pixels_raw > 0
            if mask.shape != truth.shape or not np.array_equal(mask, arrays[name + '_mask'].astype(bool)):
                raise ValueError('submitted PNG differs from inferred native mask')
            if not set(np.unique(pixels_raw)).issubset({0, 255}):
                raise ValueError('invalid submitted PNG encoding')
            label, reject = bool(int(row['label'])), bool(mask.any())
            count = np.array([np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth),
                              reject and label, reject and not label, not reject and label, not reject and not label], dtype=np.int64)
            values.append(count.tolist())
            for subset in ('all', 'regular' if row['id'].endswith('_regular.png') else 'shift'):
                totals[name][subset] += count
                pro[name][subset].add(arrays[name + '_map'].astype(np.float32), truth)
            hashes[png.relative_to(folder).as_posix()] = hash_file(png)
        j = anchor_indices[row['id']]
        if labels[i] != anchor['labels'][j]:
            raise ValueError('M02 and learned-head labels differ')
        paired_scalar.append(values)
        paired_anchor.append([anchor['counts'][j], values[1]])
    rows = {name: {s: metrics(count, pro[name][s].curves((.05,), num_thresholds=512)[.05].au_pro) for s, count in groups.items()}
            for name, groups in totals.items()}
    scalar_counts = {'ids': ids, 'labels': labels, 'counts': paired_scalar}
    anchor_counts = {'ids': ids, 'labels': labels, 'counts': paired_anchor}
    boot = payload['contract']['decision']
    return {'status': 'evaluated', 'category': cat, 'rows': rows, 'anchor': payload['anchor'][cat],
            'paired_vs_scalar': scalar_counts, 'paired_vs_anchor': anchor_counts,
            'bootstrap_vs_scalar': paired_object_bootstrap({cat: scalar_counts}, resamples=boot['bootstrap_resamples'], seed=boot['bootstrap_seed']),
            'bootstrap_vs_anchor': paired_object_bootstrap({cat: anchor_counts}, resamples=boot['bootstrap_resamples'], seed=boot['bootstrap_seed']),
            'mask_png_sha256': hashes, 'native_pngs_checked': 2 * len(ids), 'all_mask_counts_from_saved_pngs': True,
            'aupro_note': 'diagnostic learned probability maps stored as float16; primary masks use prequantization probabilities',
            'promotion': False}
