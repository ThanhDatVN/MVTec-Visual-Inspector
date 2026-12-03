"""Check collected PCA/KNN provenance and pre-public numerical receipts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path('reports/studies/modal/subspace-map-pilot')


def read(path):
    return json.loads(path.read_text())


def main():
    launch = read(ROOT / 'launch.json')
    if hashlib.sha256(Path('scripts/modal_subspace_map_pilot.py').read_bytes()).hexdigest() != launch['worker_sha256']:
        raise ValueError('registered numerical worker changed')
    original = launch['original_payload']
    for name, digest in original['worker_sources'].items():
        if hashlib.sha256((Path('scripts') / name).read_bytes()).hexdigest() != digest:
            raise ValueError('original bank/feature source changed')
    categories = {}
    for cat in launch['contract']['categories']:
        folder = ROOT / cat
        if not (folder / 'inference.json').exists():
            continue
        inference = read(folder / 'inference.json')
        normalizer = read(folder / 'normalizer.json')
        bank = read(Path('reports/studies/modal/vector-residual-fit') / cat / 'bank-metadata.json')
        if inference['bank_sha256'] != bank['sha256'] or inference['bank_source_ids'] != original['partitions'][cat]['bank']:
            raise ValueError('matched original bank identity differs')
        expected = {r['id']: r for r in original['manifests'][cat]['entries'] if r['split'] == 'test_public'}
        if len(inference['records']) != len(expected) or {r['id'] for r in inference['records']} != set(expected):
            raise ValueError('paired public prediction identities differ')
        if any(r['label'] != expected[r['id']]['label'] for r in inference['records']):
            raise ValueError('public labels differ from original manifest')
        if inference['key'] != normalizer['key'] or normalizer['test_features_opened']:
            raise ValueError('normal scales were not frozen with the declared map identity')
        if any(len(v) != 4 or any(not math.isfinite(x) or x <= 0 for x in v) for v in normalizer['scales'].values()):
            raise ValueError('invalid normal-only map scales')
        normal_count = sum(r['split'] == 'validation' for r in original['manifests'][cat]['entries'])
        if normalizer['normal_images'] != normal_count:
            raise ValueError('true-validation normal count differs')
        for row in inference['pca_profile']:
            if not 0 < row['rank'] < 1280 or row['retained_ev'] < .99 or row['orthogonality_error'] > 1e-8 or row['discarded_energy_relative_error'] > 1e-8 or abs(row['orthogonal_probe_score_expected_025'] - .25) > 1e-8:
                raise ValueError('pre-public float64 PCA numerical gate failed')
        if len(inference['knn_replay_rms']) != 4 or max(inference['knn_replay_rms']) > 1e-4 or inference['normal_only_peak_vram_gib'] > 20:
            raise ValueError('pre-public KNN/VRAM gate failed')
        result = ROOT / f'{cat}-result.json'
        if result.exists():
            scored = read(result)
            if not scored['all_maps_verified_before_scoring'] or scored['map_precision'] != 'float32' or scored['images'] != len(expected):
                raise ValueError('saved-map scoring receipt differs')
            if any(not 0 <= v <= 1 for m in scored['aupro_005'].values() for v in m.values()):
                raise ValueError('invalid AU-PRO value')
        categories[cat] = {'images': len(expected), 'normal_images': normal_count,
                           'pca_ranks': [r['rank'] for r in inference['pca_profile']],
                           'pre_public_normal_gates_passed': True, 'masks_generated': inference['masks_generated']}
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in ROOT.rglob('*.json') if p.name not in ('artifact-audit.json', 'summary.json', 'local-validation.json')}
    receipt = {'status': 'passed', 'scope': 'local metadata/source/numerical-receipt consistency, not independent binary-model rehash',
               'categories': categories, 'worker_hash_matches_launch': True, 'metadata_sha256': hashes}
    (ROOT / 'artifact-audit.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({'status': receipt['status'], 'categories': categories}, indent=2))


if __name__ == '__main__':
    main()
