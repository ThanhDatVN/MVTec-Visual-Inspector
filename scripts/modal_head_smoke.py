"""Exercise the exact training/evaluation path with tiny artificial feature maps."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline

app = modal.App('mvi-head-runtime-smoke', image=baseline.image)


@app.function(cpu=4, memory=8192, timeout=90, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def smoke():
    import copy
    import time

    import numpy as np
    from modal_head_cache import complete
    from modal_head_common import save_npz
    from modal_head_training import train
    from PIL import Image

    started = time.perf_counter()
    contract = json.loads(Path('/workspace/configs/experiments/modal/matched-head-pilot-v1.json').read_text())
    contract = copy.deepcopy(contract)
    contract['category'] = 'synthetic_fixture'
    contract['role'] = 'runtime smoke; artificial features only'
    contract['heads'].update(steps=2, batch_size=2, crop_size=8, statistics_crops=32,
                              validation_crops=12, validation_every=1)
    cache = Path('/results/head-runtime-fixture/cache')
    cache.mkdir(parents=True, exist_ok=True)
    key = 'artificial-runtime-fixture-v1'
    baseline.write_json(cache / 'prepared.json', {'cache_key': key})
    ids = [f'synthetic_fixture/train/good/{i:03d}_regular.png' for i in range(4)]

    def arrays(identity, group, positive=False):
        layers = np.ones((4, 4, 4), dtype=np.float16)
        wrn = np.ones((4, 4), dtype=np.float16)
        mask = np.zeros((16, 16), bool)
        if positive:
            layers[:, 1:3, 1:3] += 2
            wrn[1:3, 1:3] += 2
            mask[4:12, 4:12] = True
        return {'layers': layers, 'wrn': wrn, 'wrn_input': np.array([64, 64]),
                'native': np.array([64, 64]), 'id': np.array(identity), 'group': np.array(group),
                **({'mask': mask} if group == 'synthetic' else {})}

    for fold in (0, 1):
        folder = cache / f'fold-{fold}'
        held = ids[fold::2]
        files = []
        for i, identity in enumerate(held):
            for group in ('head', 'synthetic'):
                path = folder / group / f'{i}.npz'
                save_npz(path, arrays(identity, group, group == 'synthetic'), key)
                files.append(path)
        for i in range(3):
            path = folder / 'validation' / f'{i}.npz'
            save_npz(path, arrays(f'normal-{i}', 'validation'), key)
            files.append(path)
        complete(folder / 'complete.json', key, {'fit_ids': [i for i in ids if i not in held],
                                                 'held_ids': held}, files)
    data_root = Path('/data/baseline/synthetic_fixture/data')
    mask_path = data_root / 'synthetic_fixture/ground_truth/mask.png'
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((64, 64), np.uint8)
    mask[16:48, 16:48] = 255
    Image.fromarray(mask).save(mask_path)
    files, outer = [], []
    for i in range(3):
        identity = f'synthetic_fixture/validation/good/{i:03d}_regular.png'
        path = cache / 'full/validation' / f'{i}.npz'
        save_npz(path, {**arrays(identity, 'validation'), 'label': np.array(0), 'mask_path': np.array('')}, key)
        files.append(path)
    for label in (0, 1):
        for i in range(3):
            images = []
            for condition in ('regular', 'shift_1'):
                identity = f"synthetic_fixture/test_public/{'bad' if label else 'good'}/{i:03d}_{condition}.png"
                images.append(identity)
                path = cache / 'full/test_public' / f'{label}-{i}-{condition}.npz'
                save_npz(path, {**arrays(identity, 'test_public', bool(label)), 'label': np.array(label),
                               'mask_path': np.array('synthetic_fixture/ground_truth/mask.png' if label else '')}, key)
                files.append(path)
            outer.append({'id': f'{label}:{i:03d}', 'fold': i, 'images': images})
    complete(cache / 'full/complete.json', key, {}, files)
    result = train(cache, {'contract': contract, 'outer': outer}, Path('/results/head-runtime-fixture/trained'))
    assert set(result['rows']) == {'lr2', 'cnn5'}
    assert result['heads']['cnn5']['parameters'] == 3073
    baseline.results.commit()
    return {'status': 'completed', 'category': 'synthetic_fixture', 'seconds': time.perf_counter() - started,
            'heads': result['heads'], 'checks': 'training, synthetic selection, full inference, masks and grouped evaluation'}


@app.local_entrypoint()
def main():
    rates = modal.Workspace.from_context().billing.rates()
    hourly = 4 * float(rates['cpu_hour_cost']) + 8 * float(rates['mem_gib_hour_cost'])
    baseline.reserve(baseline.REPO / 'artifacts/modal/head-smoke-ledger.jsonl',
                     category='synthetic_fixture', action='runtime-smoke', hourly=hourly, seconds=90, cap=.02)
    result = smoke.remote()
    baseline.write_json(baseline.REPO / 'reports/studies/modal/head-pilot/runtime-smoke.json', result)
    print(json.dumps(result, indent=2))
