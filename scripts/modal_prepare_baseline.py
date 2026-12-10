"""Pack public-only full-category M02 data and pinned historical component controls."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from data_fetch_mvtec_ad2 import PAGE, archive_links

from inspector.config import load_config
from inspector.data import load_category
from inspector.utils.hashing import hash_file, hash_object


def main() -> None:
    cfg = load_config('configs/experiments/modal/baseline-v1.yaml')
    root = Path('data/raw/mvtec_ad2')
    out = Path('artifacts/modal/baseline')
    out.mkdir(parents=True, exist_ok=True)
    controls = json.loads(Path('reports/studies/modal/image-control.json').read_text())['provenance']
    protocol = json.loads(Path('reports/studies/modal/object-folds.json').read_text())
    links = archive_links()
    manifests = []
    for cat in cfg['categories']:
        idx = load_category(root, cat, layout='mvtec_ad2')
        observed = {s: idx[s].manifest()['manifest_sha256'] for s in cfg['splits']}
        if observed != protocol['categories'][cat]['content_manifests']:
            raise ValueError(f'content changed since frozen protocol: {cat}')
        entries = []
        for split in cfg['splits']:
            for sample in idx[split]:
                entries.append({'id': sample.rel_id(root), 'split': split, 'label': sample.label,
                                'sha256': hash_file(sample.image_path),
                                'mask': sample.mask_path.relative_to(root).as_posix() if sample.mask_path else None,
                                'mask_sha256': hash_file(sample.mask_path) if sample.mask_path else None})
        reference = {}
        sources = {}
        for kind, rid in zip(('tiled_knn', 'patchcore'), controls[cat]['run_ids']):
            source = Path('reports/runs') / rid
            spec = json.loads((source / 'spec.json').read_text())
            if spec['model']['name'] != kind or spec['seed'] != cfg['seed']:
                raise ValueError('historical control identity mismatch')
            reference[kind] = {'run_id': rid, 'spec': spec,
                               'files': {p.name: hash_file(p) for p in source.iterdir() if p.is_file()}}
            sources[kind] = source
        body = {'category': cat, 'config': cfg, 'protocol_hash': protocol['manifest_hash'],
                'content_manifests': observed, 'entries': entries, 'reference': reference,
                'source_archive': {'page': PAGE, 'url': links[cat],
                                   'selection': 'manifest_verified_public_members_only'}}
        manifest = {**body, 'manifest_hash': hash_object(body)}
        manifest_path = out / f'{cat}.json'
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        archive = out / f'{cat}.tar'
        with tarfile.open(archive, 'w') as tar:
            # Images are fetched by a CPU worker directly from the official source.
            # Only small manifests and historical prediction controls cross the host uplink.
            for kind, source in sources.items():
                for path in sorted(source.iterdir()):
                    if path.is_file():
                        tar.add(path, arcname=f'reference/{kind}/{path.name}', recursive=False)
            tar.add(manifest_path, arcname='manifest.json')
        item = {'category': cat, 'manifest_hash': manifest['manifest_hash'],
                'archive_sha256': hash_file(archive), 'archive_bytes': archive.stat().st_size,
                'counts': {s: len(idx[s]) for s in cfg['splits']}}
        manifests.append(item)
        # Persist each completed bundle so the first category can launch during later packing.
        (out / 'bundles.json').write_text(json.dumps(manifests, indent=2), encoding='utf-8')
        print(json.dumps(item), flush=True)
    report = Path('reports/studies/modal/baseline-bundles.json')
    report.write_text(json.dumps(manifests, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
