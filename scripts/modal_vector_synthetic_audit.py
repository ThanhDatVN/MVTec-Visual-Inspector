"""Measure visible signal in the frozen pilot's synthetic normal-image crops."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from modal_vector_fit_common import chosen_windows, derivative, records
from modal_vector_residual_model import crop_window
from PIL import Image

ROOT = Path('reports/studies/modal/vector-residual-fit')


def main():
    launch = json.loads((ROOT / 'launch.json').read_text())
    payload = launch['payload']
    rows = []
    for cat, groups in payload['partitions'].items():
        expected = {r['id']: r['sha256'] for r in payload['manifests'][cat]['entries']}
        identity, crop = None, None
        for row in records(groups):
            if row['kind'] in ('normal', 'gain'):
                continue
            if identity != row['id']:
                identity = row['id']
                if '/train/good/' not in identity:
                    raise ValueError('this audit only opens original training normals')
                path = Path('data/raw/mvtec_ad2') / identity
                if hashlib.sha256(path.read_bytes()).hexdigest() != expected[identity]:
                    raise ValueError('local normal source differs from frozen manifest')
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert('RGB'))
                crop = crop_window(rgb, chosen_windows(*rgb.shape[:2], identity)[0])
            changed, mask = derivative(crop, cat, identity, row['kind'])
            contrast = np.max(np.abs(changed.astype(np.int16) - crop.astype(np.int16)), axis=2)
            target512 = mask.reshape(512, 2, 512, 2).any((1, 3))
            rows.append({**row, 'category': cat, 'mask_pixels': int(mask.sum()),
                         'changed_gt0': int(np.sum(mask & (contrast > 0))),
                         'changed_ge8': int(np.sum(mask & (contrast >= 8))),
                         'changed_ge16': int(np.sum(mask & (contrast >= 16))),
                         'changed_outside_mask': int(np.sum(~mask & (contrast > 0))),
                         'mean_max_rgb_delta_in_mask': float(contrast[mask].mean()) if mask.any() else 0.,
                         'positive_fraction_native': float(mask.mean()),
                         'positive_fraction_target512': float(target512.mean())})
    summary = {}
    for cat in payload['partitions']:
        summary[cat] = {}
        for role in ('head_train', 'head_holdout'):
            for family in ('stable', 'ring'):
                group = [r for r in rows if r['category'] == cat and r['role'] == role and r['kind'].startswith(family)]
                if not group:
                    continue
                pixels = sum(r['mask_pixels'] for r in group)
                summary[cat][role + '/' + family] = {
                    'records': len(group), 'originals': len({r['id'] for r in group}),
                    'mask_pixels': pixels,
                    'unchanged_mask_fraction': 1 - sum(r['changed_gt0'] for r in group) / max(1, pixels),
                    'low_contrast_lt8_mask_fraction': 1 - sum(r['changed_ge8'] for r in group) / max(1, pixels),
                    'entirely_invisible_records': sum(r['changed_gt0'] == 0 for r in group),
                    'outside_mask_changes': sum(r['changed_outside_mask'] for r in group),
                    'mean_positive_fraction_native': float(np.mean([r['positive_fraction_native'] for r in group])),
                    'mean_positive_fraction_target512': float(np.mean([r['positive_fraction_target512'] for r in group]))}
    receipt = {'role': 'normal-only local generator diagnostic; no new detector accuracy',
               'numpy': np.__version__, 'opencv': cv2.__version__,
               'registered_generator_unchanged': True, 'test_images_opened': 0,
               'launch_sha256': hashlib.sha256((ROOT / 'launch.json').read_bytes()).hexdigest(),
               'summary': summary, 'records': rows}
    (ROOT / 'synthetic-visibility-audit.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
