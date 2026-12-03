"""Label-aware error diagnosis only; no deployable threshold or model is fitted."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path('reports/studies/modal/mask-research-20261203')
PILOT = Path('reports/studies/modal/native-cnn-pilot')
ARTIFACTS = Path('artifacts/modal/native-cnn-pilot/audit')


def f1(counts):
    tp, fp, fn = (int(v) for v in counts[:3])
    return 2 * tp / max(1, 2 * tp + fp + fn)


def grid_counts(truth, factor=4):
    """Exact native pixels belonging to each nearest-upsampled work cell."""
    import cv2

    h, w = truth.shape
    gh, gw = max(1, h // factor), max(1, w // factor)
    cells = np.arange(gh * gw, dtype=np.float32).reshape(gh, gw)
    labels = cv2.resize(cells, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    total = np.bincount(labels.ravel(), minlength=gh * gw)
    positive = np.bincount(labels[truth], minlength=gh * gw)
    keep = positive > 0
    return positive[keep], total[keep]


def grid_oracle_f1(positive, area, total_positive):
    """Best possible pooled pixel F1 for arbitrary work-cell masks, using GT.

    Every selected cell has reward=positive pixels and cost=its native area.
    An optimal F1 mask is a prefix sorted by positive/area. This excludes
    morphology and is a label-privileged representational ceiling, not a model.
    """
    if not total_positive:
        return 0.
    positive, area = np.asarray(positive), np.asarray(area)
    order = np.argsort(-(positive / area), kind='stable')
    tp, prediction = np.cumsum(positive[order]), np.cumsum(area[order])
    return float(np.max(2 * tp / (prediction + total_positive), initial=0.))


def count_diagnosis(result):
    out = {}
    for cat, row in result['categories'].items():
        paired = row['paired_counts']
        ids = paired['ids']
        labels = np.asarray(paired['labels'])
        counts = np.asarray(paired['counts'], dtype=np.int64)
        regular = np.asarray([i.endswith('_regular.png') for i in ids])
        category = {}
        for arm, mode in enumerate(('resize1280', 'native')):
            totals = counts[:, arm].sum(0)
            normal = counts[labels == 0, arm].sum(0)
            anomalous = counts[labels == 1, arm].sum(0)
            # Perfectly recognizing normal images is impossible in deployment;
            # this bound isolates what an image-rejection gate could fix at most.
            oracle = totals.copy()
            oracle[1] -= normal[1]
            groups = {}
            for label, condition in ((0, 'normal'), (1, 'anomalous')):
                for subset, members in (('regular', regular), ('shift', ~regular)):
                    selected = (labels == label) & members
                    c = counts[selected, arm].sum(0)
                    groups[condition + '_' + subset] = {'images': int(selected.sum()), 'counts': c.tolist()}
            category[mode] = {'segf1': f1(totals), 'normal_false_positive_pixels': int(normal[1]),
                              'anomalous_image_false_positive_pixels': int(anomalous[1]),
                              'fraction_fp_inside_anomalous_images': float(anomalous[1] / max(1, totals[1])),
                              'oracle_remove_all_normal_masks_segf1': f1(oracle), 'groups': groups}
        out[cat] = category
    return out


def boundary_diagnosis(result):
    import cv2
    from PIL import Image

    from inspector.data import load_category

    cv2.setNumThreads(4)
    out = {}
    bands = (4, 16, 64)
    for cat, row in result['categories'].items():
        index = load_category('data/raw/mvtec_ad2', cat, layout='mvtec_ad2')['test_public']
        samples = {s.rel_id(index.root): s for s in index}
        counts = np.asarray(row['paired_counts']['counts'])
        totals = {mode: {'fp_distance_bands_0to4_4to16_16to64_over64': np.zeros(4, dtype=np.int64),
                         'normal_small_mask_images_le64px': 0, 'normal_rejected_images': 0}
                  for mode in ('resize1280', 'native')}
        for i, identity in enumerate(row['paired_counts']['ids']):
            sample = samples[identity]
            if sample.mask_path:
                with Image.open(sample.mask_path) as im:
                    truth = np.asarray(im) > 0
                if not truth.any():
                    raise ValueError('anomalous ground truth is unexpectedly empty')
                distance = cv2.distanceTransform((~truth).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            else:
                truth = distance = None
            for arm, mode in enumerate(totals):
                with Image.open(ARTIFACTS / cat / 'fused' / mode / 'masks' / f'{i:04d}.png') as im:
                    mask = np.asarray(im) > 0
                if truth is None:
                    area = int(mask.sum())
                    totals[mode]['normal_rejected_images'] += int(area > 0)
                    totals[mode]['normal_small_mask_images_le64px'] += int(0 < area <= 64)
                else:
                    fp = mask & ~truth
                    if fp.sum() != counts[i, arm, 1]:
                        raise ValueError('boundary audit differs from scored mask counts')
                    bins = np.searchsorted(bands, distance[fp], side='left')
                    totals[mode]['fp_distance_bands_0to4_4to16_16to64_over64'] += np.bincount(bins, minlength=4)
        for mode in totals:
            key = 'fp_distance_bands_0to4_4to16_16to64_over64'
            totals[mode][key] = totals[mode][key].tolist()
        out[cat] = totals
    return out


def geometry_diagnosis(categories=('can', 'sheet_metal', 'wallplugs')):
    import cv2
    from PIL import Image

    from inspector.data import load_category
    from inspector.postproc.binarize import MaskRule

    out = {}
    for cat in categories:
        index = load_category('data/raw/mvtec_ad2', cat, layout='mvtec_ad2')['test_public']
        manifest = json.loads((Path('artifacts/modal/baseline') / f'{cat}.json').read_text())
        if index.manifest()['manifest_sha256'] != manifest['content_manifests']['test_public']:
            raise ValueError('geometry data differs from the scored dataset')
        positive, area, components, count_rows = [], [], [], []
        pixels, anomaly_images = 0, 0
        for sample in index:
            if sample.mask_path is None:
                continue
            with Image.open(sample.mask_path) as im:
                truth = np.asarray(im) > 0
            anomaly_images += 1
            pixels += int(truth.sum())
            p, a = grid_counts(truth)
            positive.append(p)
            area.append(a)
            _, _, stats, _ = cv2.connectedComponentsWithStats(truth.astype(np.uint8), connectivity=8)
            components.extend(stats[1:, (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA)].tolist())
            # Fixed perfect-score replay. This is NOT an upper bound with morphology:
            # an alternative pre-morphology map could compensate for erosion.
            predicted = MaskRule(mark=.9).apply(truth.astype(np.float32), .5)
            count_rows.append([np.sum(predicted & truth), np.sum(predicted & ~truth), np.sum(~predicted & truth)])
        component = np.asarray(components)
        counts = np.asarray(count_rows, dtype=np.int64).sum(0)
        out[cat] = {'anomalous_images': anomaly_images, 'ground_truth_pixels': pixels,
                    'connected_components': len(components),
                    'component_area_quantiles_10_50_90': np.quantile(component[:, 2], [.1, .5, .9]).tolist(),
                    'fraction_components_area_le16': float(np.mean(component[:, 2] <= 16)),
                    'fraction_components_bbox_short_side_le4': float(np.mean(component[:, :2].min(1) <= 4)),
                    'oracle_arbitrary_quarter_grid_segf1': grid_oracle_f1(np.concatenate(positive), np.concatenate(area), pixels),
                    'perfect_binary_gt_score_v5_rule_tau05_replay_segf1': f1(counts),
                    'perfect_score_replay_pixel_counts': counts.tolist(),
                    'test_manifest_sha256': index.manifest()['manifest_sha256']}
    return out


def can_perfect_score_ablation():
    from dataclasses import replace

    from PIL import Image

    from inspector.data import load_category
    from inspector.postproc.binarize import MaskRule

    index = load_category('data/raw/mvtec_ad2', 'can', layout='mvtec_ad2')['test_public']
    expected = json.loads((Path('artifacts/modal/baseline/can.json')).read_text())['content_manifests']['test_public']
    if index.manifest()['manifest_sha256'] != expected:
        raise ValueError('can ablation data manifest changed')
    rules = {'v5_without_erosion': replace(MaskRule(mark=.9), erosion=0),
             'quarter_threshold_only': MaskRule(lower=1., closing_radius=0, closing_angles=0,
                                                erosion=0, work_downscale=4, fill=False, mark=.9)}
    counts = {name: np.zeros(3, dtype=np.int64) for name in rules}
    for sample in index:
        if sample.mask_path is None:
            continue
        with Image.open(sample.mask_path) as im:
            truth = np.asarray(im) > 0
        for name, rule in rules.items():
            predicted = rule.apply(truth.astype(np.float32), .5)
            counts[name] += [np.sum(predicted & truth), np.sum(predicted & ~truth), np.sum(~predicted & truth)]
    return {name: {'segf1': f1(c), 'pixel_counts': c.tolist()} for name, c in counts.items()}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--can-ablation-only', action='store_true')
    args = parser.parse_args()
    result = json.loads((PILOT / 'result.json').read_text())
    audit = json.loads((PILOT / 'artifact-audit.json').read_text())
    if audit['status'] != 'passed':
        raise ValueError('diagnosis requires checksum/count-audited masks')
    if args.can_ablation_only:
        row = json.loads((ROOT / 'diagnostics.json').read_text())
        if row['counts'] != count_diagnosis(result):
            raise ValueError('cannot append geometry diagnosis to changed model results')
    else:
        row = {'role': 'label-aware development diagnosis only; no model or threshold selected',
               'counts': count_diagnosis(result), 'boundaries': boundary_diagnosis(result),
               'geometry': geometry_diagnosis(), 'new_cloud_compute_usd': 0., 'promotion': False}
    row['can_perfect_score_ablation'] = can_perfect_score_ablation()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'diagnostics.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
    print(json.dumps(row, indent=2))


if __name__ == '__main__':
    main()
