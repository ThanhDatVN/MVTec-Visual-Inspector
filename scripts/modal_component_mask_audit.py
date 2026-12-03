"""Re-read all saved mask PNGs and GT in account 1, sharing the 0.60 USD cap."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_component_mask_screen import LAUNCH, ROOT, attempt

app = modal.App('mvi-component-mask-audit', image=baseline.image)


@app.function(cpu=4, memory=4096, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def audit(payload, directory, hourly):
    def run():
        import numpy as np
        from modal_round2_common import frozen_baseline_paths
        from PIL import Image

        from inspector.evaluate import SplitPredictions
        from inspector.utils.hashing import hash_file

        baseline.data.reload()
        folder = Path(directory)
        result = json.loads((folder / 'result.json').read_text())
        if result['status'] != 'completed':
            raise ValueError('audit requires the complete frozen screen')
        categories, files = {}, {}
        for cat, row in result['categories'].items():
            base, _, _, _ = frozen_baseline_paths(cat, payload['controls'][cat])
            output = folder / 'public' / cat
            pred = SplitPredictions.load(output / 'control', 'test_public', root=base / 'data')
            if pred.ids != row['paired_counts']['ids'] or pred.labels.tolist() != row['paired_counts']['labels']:
                raise ValueError('saved predictions and mask-count IDs differ')
            for i, truth in enumerate(pred.masks()):
                masks = []
                for arm, policy in enumerate(('control', 'candidate')):
                    path = output / policy / 'masks' / f'{i:04d}.png'
                    with Image.open(path) as image:
                        pixels = np.asarray(image)
                    if pixels.shape != truth.shape or not set(np.unique(pixels)).issubset({0, 255}):
                        raise ValueError('mask geometry or encoding mismatch')
                    mask = pixels > 0
                    reject, label = bool(mask.any()), bool(pred.labels[i])
                    counts = [int(np.sum(mask & truth)), int(np.sum(mask & ~truth)), int(np.sum(~mask & truth)),
                              int(reject and label), int(reject and not label), int(not reject and label), int(not reject and not label)]
                    if counts != row['paired_counts']['counts'][i][arm]:
                        raise ValueError('mask PNG does not reproduce reported per-image counts')
                    files[path.relative_to(folder).as_posix()] = hash_file(path)
                    masks.append(mask)
                if masks[0].any() != masks[1].any() or np.any(masks[0] & ~masks[1]):
                    raise ValueError('saved mask invariants failed')
            for suffix, expected in row['audit']['map_files_sha256'].items():
                for policy in ('control', 'candidate'):
                    path = output / policy / f'test_public.{suffix}'
                    if hash_file(path) != expected:
                        raise ValueError('continuous map copy differs from canonical control')
            categories[cat] = {'images': len(pred.ids), 'mask_pngs_checked': 2 * len(pred.ids),
                               'per_image_counts_exact': True, 'maps_sha256_exact': True, 'mask_invariants_passed': True}
            print(f'{cat}: audited {2 * len(pred.ids)} native PNGs', flush=True)
        row = {'status': 'passed', 'categories': categories, 'mask_files_sha256': files}
        baseline.write_json(folder / 'artifact-audit.json', row)
        baseline.results.commit()
        return {'status': 'passed', 'categories': categories}
    return attempt(payload, directory, 'artifact-audit', 600, hourly, run)


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('mask audit must use account 1')
    launch = json.loads(LAUNCH.read_text())
    directory = launch['remote_directory']
    result = json.loads(b''.join(baseline.results.read_file(directory + '/result.json')))
    if result['status'] != 'completed':
        raise ValueError('screen has not completed; no audit launched')
    rates = modal.Workspace.from_context().billing.rates()
    hourly = 4 * float(rates['cpu_hour_cost']) + 4 * float(rates['mem_gib_hour_cost'])
    call = audit.spawn(launch['payload'], '/results' + directory, hourly)
    baseline.write_json(ROOT / 'audit-launch.json', {'function_call_id': call.object_id, 'hourly_usd': hourly})
    print(json.dumps({'call_id': call.object_id, 'uses_same_stage_cap_usd': .6}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    raw = b''.join(baseline.results.read_file(launch['remote_directory'] + '/artifact-audit.json'))
    (ROOT / 'artifact-audit.json').write_bytes(raw)
    print(json.dumps({'audit_collected': True}))
