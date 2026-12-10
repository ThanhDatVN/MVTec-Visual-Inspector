"""Post-result validity diagnostic for downloaded, SHA-pinned public map captures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from modal_mask_statistics import object_groups
from PIL import Image

ROOT = Path('reports/studies/modal/subspace-map-pilot')


def main():
    launch = json.loads((ROOT / 'launch.json').read_text())
    records = json.loads(Path('artifacts/modal/subspace-map-pilot/audit-maps/manifest.json').read_text())
    expected = {r['id']: r for r in launch['original_payload']['manifests']['can']['entries']}
    rows = []
    for record in records:
        path = Path(record['local_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('downloaded paired map differs from GPU receipt')
        entry = expected[record['id']]
        with Image.open(Path('data/raw/mvtec_ad2') / record['id']) as image:
            shape = (image.height, image.width)
        if entry['mask']:
            truth_path = Path('data/raw/mvtec_ad2') / entry['mask']
            if hashlib.sha256(truth_path.read_bytes()).hexdigest() != entry['mask_sha256']:
                raise ValueError('local public ground truth differs from original manifest')
            with Image.open(truth_path) as image:
                truth = np.asarray(image.convert('L')) > 0
        else:
            truth = np.zeros(shape, bool)
        scores = {}
        with np.load(path, allow_pickle=False) as arrays:
            for name in ('knn', 'pca'):
                value = arrays[name]
                if value.shape != shape or truth.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all() or value.std() <= 0:
                    raise ValueError('nonfinite, empty, constant or incorrectly shaped paired map')
                q95 = float(np.quantile(value[~truth], .95))
                scores[name] = {'min': float(value.min()), 'max': float(value.max()), 'std': float(value.std()),
                                'negative_p95': q95, 'positive_max': float(value[truth].max()) if truth.any() else None,
                                'positive_pixels_over_image_negative_p95': int(np.sum(value[truth] > q95))}
        rows.append({'id': record['id'], 'map_sha256': record['sha256'], 'ground_truth_sha256': entry['mask_sha256'],
                     'gt_pixels': int(truth.sum()), 'scores': scores})
    groups = object_groups([r['id'] for r in records], [r['label'] for r in records])
    receipt = {'role': 'post-result map/GT validity diagnostic, not a new detector or operating threshold',
               'checkpoints_checked': len(rows), 'original_objects': len(set(groups)),
               'all_selected_checkpoints_and_gt_sha_verified': True, 'rows': rows,
               'scope': 'first two normal and two anomalous captures; repeated captures belong to the same original object'}
    (ROOT / 'can-artifact-probe.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({'captures': len(rows), 'original_objects': len(set(groups)), 'status': 'passed'}))


if __name__ == '__main__':
    main()
