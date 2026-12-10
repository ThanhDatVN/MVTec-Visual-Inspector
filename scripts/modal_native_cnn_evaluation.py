"""Common native-pixel smoothing, fixed fusion/masks, and paired counts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np


def evaluate_category(cat, payload, directory):
    import cv2
    from ad2_e21_fusion import p95, quarter
    from PIL import Image
    from server_export_submission import mask_policy

    from inspector.config import load_config
    from inspector.evaluate import EvalConfig, SplitPredictions, evaluate
    from inspector.postproc.binarize import validation_thresholds

    cv2.setNumThreads(4)
    root = Path('/data/native-cnn') / cat / 'data'
    base = Path(directory) / cat
    dino_root = Path('/data/native-cnn-import') / cat / 'dino'
    dino = {s: SplitPredictions.load(dino_root, s, root=root) for s in ('validation', 'test_public')}
    dino_sigma = payload['manifests'][cat]['reference']['tiled_knn']['spec']['evaluation']['smoothing_sigma']
    dino_norm = p95(dino['validation'], dino_sigma)
    dino_maps = {s: {identity: quarter(m) for identity, m in zip(pred.ids, pred.native_maps(dino_sigma))}
                 for s, pred in dino.items()}
    mask_name, gains, rule = mask_policy(load_config('/workspace/configs/recipes/candidate-v5-fusion.yaml'))
    rows, paired, identities, labels = {}, {}, None, None
    calibration = {}
    for mode in payload['contract']['variants']:
        cnn = {}
        for split in ('validation', 'test_public'):
            pred = SplitPredictions.load(base / mode, split, root=root)
            # Both arms get sigma=4 in physical/native pixels, independent of input resize.
            native_maps = [quarter(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4.)) for m in pred.native_maps(0.)]
            cnn[split] = replace(pred, raw_maps=native_maps, input_sizes=list(pred.native_sizes),
                                 scores=np.array([float(m.max()) for m in native_maps]))
        norm = p95(cnn['validation'], 0.)
        if min(norm, dino_norm) <= 0:
            raise ValueError('normal-validation P95 is not positive')
        fused = {}
        for split, pred in cnn.items():
            if set(pred.ids) != set(dino[split].ids):
                raise ValueError('CNN and frozen DINO image identities differ')
            maps = [np.maximum(m / norm, dino_maps[split][identity] / dino_norm)
                    for identity, m in zip(pred.ids, pred.raw_maps)]
            fused[split] = replace(pred, raw_maps=maps, scores=np.array([float(m.max()) for m in maps]))
        val, test = fused['validation'], fused['test_public']
        lo, hi = val.raw_range()
        threshold = validation_thresholds(val.native_maps(0.), lo, hi, gains=gains)[mask_name]
        calibration[mode] = {'cnn_p95': norm, 'dino_p95': dino_norm, 'mask_threshold': threshold,
                             'mask_rule': rule.as_dict(), 'source': 'normal validation only'}
        from modal_baseline import write_json
        write_json(base / 'calibration.json', calibration)
        # Fitted calibration is stored before opening any test ground-truth masks.
        metrics = evaluate(val, test, EvalConfig(smoothing_sigma=0., report_oracle=False))
        counts = {s: np.zeros(7, dtype=np.int64) for s in ('all', 'regular', 'shift')}
        image_rows = []
        for i, (native, truth) in enumerate(zip(test.native_maps(0.), test.masks())):
            mask = rule.apply(native, threshold)
            target = base / 'fused' / mode / 'masks'
            target.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(target / f'{i:04d}.png')
            reject, label = bool(mask.any()), bool(test.labels[i])
            values = [int(np.sum(mask & truth)), int(np.sum(mask & ~truth)), int(np.sum(~mask & truth)),
                      int(reject and label), int(reject and not label), int(not reject and label), int(not reject and not label)]
            image_rows.append(values)
            for subset in ('all', 'regular' if test.ids[i].endswith('_regular.png') else 'shift'):
                counts[subset] += values
        primary = {}
        for subset, c in counts.items():
            tp, fp, fn, itp, ifp, ifn, itn = (int(x) for x in c)
            primary[subset] = {'segf1': 2 * tp / max(1, 2 * tp + fp + fn), 'classf1': 2 * itp / max(1, 2 * itp + ifp + ifn),
                               'normal_image_fpr': ifp / max(1, ifp + itn), 'pixel_counts': [tp, fp, fn],
                               'image_counts': [itp, ifp, ifn, itn]}
        rows[mode] = {'metrics': metrics, 'primary_mask': primary, 'calibration': calibration[mode]}
        paired[mode] = image_rows
        if identities is not None and (identities != test.ids or labels != test.labels.tolist()):
            raise ValueError('resolution arms have unaligned images')
        identities, labels = test.ids, test.labels.tolist()
        for pred in fused.values():
            pred.save(base / 'fused' / mode, relative_to=root)
    order = payload['contract']['variants']
    return {'status': 'completed', 'category': cat, 'rows': rows,
            'paired_counts': {'ids': identities, 'labels': labels,
                              'counts': np.stack([paired[mode] for mode in order], axis=1).tolist()},
            'anchor': payload['anchor'][cat], 'promotion': False}
