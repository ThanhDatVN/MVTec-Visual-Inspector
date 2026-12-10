"""Full-frame, normal-only gain-pair features for isolated adapter/decoder pilots."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz
from modal_round2_common import reserve_call
from modal_round3_common import attempt, encoder, launch_payload, load_pool

app = modal.App('mvi-round3-normal-pairs', image=baseline.image)
STUDY = 'round3-normal-pairs'
ROOT = baseline.REPO / 'reports/studies/modal' / STUDY


def compute(cat, payload, directory):
    import numpy as np
    import torch
    from modal_native_cnn_training import lattice_indices

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    model, transform = encoder(payload)
    pool, _, receipts = load_pool(cat, payload)
    cfg = payload['contract']
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'train'}
    records, replay = [], []
    torch.cuda.reset_peak_memory_stats()
    for i, source in enumerate(receipts):
        identity = source['id']
        row = expected[identity]
        path = Path('/data/native-cnn') / cat / 'data' / identity
        if row['label'] or hash_file(path) != row['sha256']:
            raise ValueError('normal training RGB changed')
        image = load_image(path)
        arrays = {'regular': pool[i * 1024:(i + 1) * 1024].copy()}
        for gain in ([1.] if i < 2 else []) + cfg['gains']:
            modified = np.rint(np.clip(image.astype(np.float32) * gain, 0, 255)).astype(np.uint8)
            with torch.inference_mode():
                desc, grid = model.extractor.embed_batch(transform.normalize_image(modified)[None])
            sampled = desc[0, lattice_indices(grid)].cpu().numpy().astype(np.float16)
            if gain == 1:
                reference = arrays['regular'].astype(np.float32)
                error = float(np.sqrt(np.mean((sampled.astype(np.float32) - reference)**2)) / max(1e-12, np.sqrt(np.mean(reference**2))))
                if error > cfg['gate']['relative_feature_rms_max']:
                    raise ValueError('regular normal feature replay failed')
                replay.append(error)
            else:
                arrays['gain075' if gain < 1 else 'gain125'] = sampled
            del desc, modified
        if any(a.shape != (1024, 512) or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('invalid normal pair features')
        target = Path(directory) / cat / 'pairs' / (fingerprint(identity)[:24] + '.npz')
        key = fingerprint({'payload': payload['identity'], 'id': identity, 'source': source})
        save_npz(target, arrays, key)
        records.append({'id': identity, 'role': 'fit' if i < cfg['fit_originals'] else 'holdout',
                        'rgb_sha256': row['sha256'], 'native': [image.shape[1], image.shape[0]],
                        'path': target.relative_to(Path(directory)).as_posix(), 'key': key, 'sha256': hash_file(target)})
        if i % 8 == 7:
            baseline.results.commit()
        if i % 16 == 0:
            print(f'{cat}: normal gain pairs {i + 1}/64', flush=True)
        del image, arrays
    peak = torch.cuda.max_memory_allocated() / 2**30
    row = {'status': 'completed', 'passed': len(replay) == 2 and peak <= cfg['gate']['maximum_vram_gib'],
           'records': records, 'regular_replay_relative_rms': replay, 'peak_vram_gib': peak,
           'fit_originals': cfg['fit_originals'], 'holdout_originals': 64 - cfg['fit_originals'],
           'source_pool_reconstructs_r3_bank': True, 'test_images_opened': 0, 'validation_images_opened': 0}
    baseline.write_json(Path(directory) / cat / 'pairs-receipt.json', row)
    baseline.results.commit()
    return {'passed': row['passed'], 'normal_originals': len(records)}


@app.function(gpu='A10', cpu=4, memory=32768, timeout=600, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-pairs', 600, hourly, lambda: compute(cat, payload, directory))


@app.function(cpu=.125, memory=512, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    reserve_call(Path(directory) / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'], seconds=1800, cap=payload['contract']['budget_usd'])
    status = {'status': 'running', 'phase': 'normal_pairs'}
    baseline.write_json(Path(directory) / 'status.json', status)
    baseline.results.commit()
    try:
        rows = {c: worker.remote(c, payload, directory, rates['gpu']) for c in payload['contract']['categories']}
        baseline.results.reload()
        result = {'status': 'completed', 'passed': all(r['passed'] for r in rows.values()), 'categories': rows, 'test_images_opened': 0}
        baseline.write_json(Path(directory) / 'result.json', result)
        status.update(status='completed', passed=result['passed'])
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1200])
    baseline.write_json(Path(directory) / 'status.json', status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    payload, rates, audit = launch_payload(STUDY, ['modal_round3_common.py', 'modal_round3_normal_pairs.py', 'modal_native_cnn_training.py'])
    planned = rates['gpu'] * 1260 / 3600 + rates['controller'] * 1830 / 3600
    if planned > payload['contract']['budget_usd'] or (ROOT / 'launch.json').exists():
        raise ValueError('budget exceeded or launch already exists')
    directory = '/results/' + STUDY + '/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'budget_reconciliation': audit})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': payload['contract']['budget_usd'], 'planned_usd': planned}))
