"""Fetch private pilot masks, then independently check native counts locally."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path('reports/studies/modal/native-cnn-pilot')
LOCAL = Path('artifacts/modal/native-cnn-pilot/audit')
MODES = ('resize1280', 'native')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def download():
    import os

    import modal

    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('audit downloads must use workspace 3')
    launch, result = read(ROOT / 'launch.json'), read(ROOT / 'result.json')
    directory = launch['remote_directory']
    volume = modal.Volume.from_name('mvi-research-results', version=2)
    names = []
    for cat, row in result['categories'].items():
        names.extend(f'{cat}/{m}/bank.npz' for m in MODES)
        names.extend((f'{cat}/fitted-banks.json', f'{cat}/calibration.json'))
        names.extend(f'{cat}/fused/{m}/masks/{i:04d}.png' for m in MODES for i in range(len(row['paired_counts']['ids'])))

    def fetch(name):
        target = LOCAL / name
        # Re-fetch the small mask set too: this records the final volume state.
        raw = b''.join(volume.read_file(directory + '/' + name))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return name, hashlib.sha256(raw).hexdigest()

    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = dict(pool.map(fetch, names))
    (LOCAL / 'download-sha256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    print(json.dumps({'downloaded_private_files': len(hashes), 'directory': str(LOCAL)}))


def check():
    import numpy as np
    from PIL import Image

    from inspector.data import load_category

    launch, result = read(ROOT / 'launch.json'), read(ROOT / 'result.json')
    hashes, audit = read(LOCAL / 'download-sha256.json'), {}
    for name, digest in hashes.items():
        if hashlib.sha256((LOCAL / name).read_bytes()).hexdigest() != digest:
            raise ValueError('downloaded artifact changed')
    for cat, row in result['categories'].items():
        index = load_category('data/raw/mvtec_ad2', cat, layout='mvtec_ad2')['test_public']
        manifest = index.manifest()['manifest_sha256']
        if manifest != launch['payload']['manifests'][cat]['content_manifests']['test_public']:
            raise ValueError('local public data differs from the scored manifest')
        samples = {s.rel_id(index.root): s for s in index}
        inference, banks = read(ROOT / f'{cat}-inference.json'), read(LOCAL / cat / 'fitted-banks.json')
        if banks != inference['banks'] or banks['native']['normal_ids'] != banks['resize1280']['normal_ids']:
            raise ValueError('fitted bank identities differ from the inference receipt')
        for mode in MODES:
            if hashes[f'{cat}/{mode}/bank.npz'] != banks[mode]['bank_sha256']:
                raise ValueError('fitted bank checksum mismatch')
            with np.load(LOCAL / cat / mode / 'bank.npz', allow_pickle=False) as z:
                if z['bank'].shape != (10000, 512) or len(set(z['candidate_indices'].tolist())) != 10000:
                    raise ValueError('bank shape or coreset identity mismatch')
        for i, identity in enumerate(row['paired_counts']['ids']):
            sample = samples[identity]
            with Image.open(sample.image_path) as im:
                shape = (im.height, im.width)
            if sample.mask_path:
                with Image.open(sample.mask_path) as im:
                    truth = np.asarray(im) > 0
            else:
                truth = np.zeros(shape, dtype=bool)
            for arm, mode in enumerate(MODES):
                with Image.open(LOCAL / cat / 'fused' / mode / 'masks' / f'{i:04d}.png') as im:
                    pixels = np.asarray(im)
                if pixels.shape != shape or not set(np.unique(pixels)).issubset({0, 255}):
                    raise ValueError('submitted mask geometry or encoding mismatch')
                mask, label = pixels > 0, bool(sample.label)
                reject = bool(mask.any())
                counts = [int(np.sum(mask & truth)), int(np.sum(mask & ~truth)), int(np.sum(~mask & truth)),
                          int(reject and label), int(reject and not label), int(not reject and label), int(not reject and not label)]
                if counts != row['paired_counts']['counts'][i][arm]:
                    raise ValueError('saved mask does not reproduce reported per-image counts')
        for arm, mode in enumerate(MODES):
            counts = np.asarray(row['paired_counts']['counts'], dtype=np.int64)[:, arm].sum(0).tolist()
            primary = row['rows'][mode]['primary_mask']['all']
            if counts != primary['pixel_counts'] + primary['image_counts']:
                raise ValueError('paired counts do not match reported category totals')
        audit[cat] = {'images': len(samples), 'native_masks_checked': 2 * len(samples),
                      'all_per_image_counts_exact': True, 'both_bank_sha256_exact': True,
                      'matched_normal_ids': True, 'local_test_manifest_sha256': manifest}
    output = {'status': 'passed', 'categories': audit, 'files_sha256': hashes,
              'dataset_pixels_location': 'ignored artifacts directory and private Modal volume only'}
    (ROOT / 'artifact-audit.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'passed', 'categories': audit}))


def snapshot():
    import dataclasses
    import os
    import subprocess
    import sys
    from datetime import datetime, timezone

    import modal

    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('final resource snapshot must use workspace 3')
    apps = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
    apps = [r for r in apps if r['description'] == 'mvi-native-cnn-pilot']
    if any(int(r['tasks']) for r in apps):
        raise ValueError('native pilot still has active tasks; no final snapshot recorded')
    workspace = modal.Workspace.from_context()
    row = {'captured_at_utc': datetime.now(timezone.utc).isoformat(),
           'summary': dataclasses.asdict(workspace.billing.summary()), 'apps': apps}
    (ROOT / 'final-workspace-billing.json').write_text(json.dumps(row, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'active_native_pilot_tasks': 0, 'workspace_gross_usd': str(row['summary']['metered_cost'])}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('download', 'check', 'snapshot'))
    action = parser.parse_args().action
    if action == 'download':
        download()
    elif action == 'check':
        check()
    else:
        snapshot()
