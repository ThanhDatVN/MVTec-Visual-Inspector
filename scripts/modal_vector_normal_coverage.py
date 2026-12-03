"""Frozen-model normal-only crop/full-frame diagnosis inside the existing cap."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_vector_fit import source_gate
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-vector-normal-coverage', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/vector-residual-fit'
LAUNCH = ROOT / 'normal-coverage-launch.json'


def compute(payload, directory, cfg):
    import numpy as np
    import torch
    from modal_vector_fit_common import above_counts, chosen_windows
    from modal_vector_fit_features import DetailEncoder, ResidualEncoder, load_arrays, setup
    from modal_vector_fit_training import image_probabilities, native_probabilities
    from modal_vector_residual_model import decoder, windows

    from inspector.data.transforms import load_image
    from inspector.utils.hashing import hash_file

    source_gate(payload)
    setup(payload)
    cat = cfg['category']
    folder = Path(directory) / cat
    fitted = json.loads((folder / 'fitted-weights.json').read_text())
    metadata = json.loads((folder / 'cache.json').read_text())
    if hash_file(folder / 'bank.npz') != fitted['bank_sha256'] or hash_file(folder / 'normal-statistics.npz') != fitted['statistics_sha256']:
        raise ValueError('frozen bank/statistics changed')
    stats_raw = load_arrays(folder / 'normal-statistics.npz')
    stats = {name: {field: stats_raw[f'{name}_{field}'] for field in ('mean', 'std')} for name in ('scalar', 'vector')}
    nets = {'scalar': decoder(2).cuda(), 'vector': decoder(1281).cuda()}
    for name, net in nets.items():
        path = folder / fitted['best'][name]['path']
        if hash_file(path) != fitted['best'][name]['sha256']:
            raise ValueError('fitted weights changed before diagnostic')
        net.load_state_dict({k: torch.from_numpy(v) for k, v in load_arrays(path).items()})
        net.eval()
    encoder, detail = ResidualEncoder(), DetailEncoder()
    encoder.load_bank(folder / 'bank.npz')
    expected = {r['id']: r for r in payload['manifests'][cat]['entries']}
    cached = {r['id']: r for r in metadata['records'] if r['role'] == 'head_holdout' and r['kind'] == 'normal'}
    thresholds = payload['contract']['calibration']['thresholds']
    calibration = {name: {r['id']: r['above'] for r in json.loads((folder / f'{name}-calibration-curves.json').read_text())['normal']
                          if r['family'] == 'normal' and '/train/good/' in r['id']} for name in nets}
    rows = []
    for i, identity in enumerate(payload['partitions'][cat]['head_holdout']):
        source = Path(payload['roots'][cat]) / identity
        if '/train/good/' not in identity or expected[identity]['label'] != 0 or hash_file(source) != expected[identity]['sha256']:
            raise ValueError('diagnostic source is not a frozen held-out training normal')
        image = load_image(source)
        record = load_arrays(folder / cached[identity]['relative_path'])
        crop = native_probabilities(record['rgb'], record, nets, stats, detail)
        full = image_probabilities(image, encoder, nets, stats, detail)
        y, x = chosen_windows(*image.shape[:2], identity)[0]
        values = {}
        for name in nets:
            crop_above = above_counts(crop[name], thresholds).tolist()
            if crop_above != calibration[name][identity]:
                raise ValueError('cached crop predictions do not replay calibration')
            owner = full[name][y[2]:y[3], x[2]:x[3]]
            corresponding = crop[name][y[2] - y[0]:y[3] - y[0], x[2] - x[0]:x[3] - x[0]]
            values[name] = {'crop_above': crop_above, 'full_above': above_counts(full[name], thresholds).tolist(),
                            'selected_owner_probability_max_abs_difference': float(np.max(np.abs(owner - corresponding))),
                            'full_fp_outside_selected_owner_at_095': int(np.sum(full[name] > .95) - np.sum(owner > .95))}
        rows.append({'id': identity, 'windows': len(windows(*image.shape[:2])),
                     'crop_pixels': record['rgb'].shape[0] * record['rgb'].shape[1], 'full_pixels': image.shape[0] * image.shape[1], 'heads': values})
        print(f'can normal coverage {i + 1}/16', flush=True)
    summary = {}
    for name in nets:
        summary[name] = {mode: {'false_positive_images_at_095': sum(r['heads'][name][mode + '_above'][-1] > 0 for r in rows),
                                'false_positive_pixels_at_095': sum(r['heads'][name][mode + '_above'][-1] for r in rows)} for mode in ('crop', 'full')}
        summary[name]['owner_parity_max_abs_difference'] = max(r['heads'][name]['selected_owner_probability_max_abs_difference'] for r in rows)
        summary[name]['owner_parity_passed'] = summary[name]['owner_parity_max_abs_difference'] <= cfg['probability_parity_tolerance_in_selected_owner']
    return {'status': 'completed', 'normal_originals': len(rows), 'optimizer_steps': 0, 'public_images_opened': 0,
            'new_operating_point_selected': False, 'fitted_before_diagnostic': fitted,
            'thresholds': thresholds, 'contract': cfg, 'summary': summary, 'rows': rows,
            'peak_vram_gib': torch.cuda.max_memory_allocated() / 2**30}


@app.function(gpu='A10', cpu=4, memory=32768, timeout=300, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def audit(payload, directory, cfg, rates):
    path = Path(directory) / 'can/normal-coverage.json'
    baseline.results.reload()
    if path.exists():
        return json.loads(path.read_text())
    row = attempt(payload, directory, 'can-normal-coverage', cfg['timeout_seconds'], rates['gpu'], lambda: compute(payload, directory, cfg))
    baseline.write_json(path, row)
    baseline.results.commit()
    return row


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3' or LAUNCH.exists():
        raise ValueError('one account-3 diagnostic launch only; collect the existing call instead')
    launch = json.loads((ROOT / 'launch.json').read_text())
    cfg_path = baseline.REPO / 'configs/experiments/modal/vector-normal-coverage-audit-v1.json'
    cfg = json.loads(cfg_path.read_text())
    reservation = launch['rates']['gpu'] * (cfg['timeout_seconds'] + 30) / 3600
    if reservation > cfg['reservation_ceiling_usd']:
        raise ValueError('normal diagnostic reservation exceeds its registered sub-envelope')
    t, rates = launch['payload']['contract']['timeouts'], launch['rates']
    planned = rates['cpu'] * (t['prepare'] + 30 + 3 * (t['evaluate'] + 30)) / 3600 + rates['controller'] * (t['controller'] + 30) / 3600
    planned += 3 * rates['gpu'] * sum(t[k] + 30 for k in ('cache', 'train', 'infer')) / 3600
    if planned + reservation > launch['payload']['contract']['budget_usd']:
        raise ValueError('diagnostic plus registered stage slots exceed the parent cap')
    call = audit.spawn(launch['payload'], '/results' + launch['remote_directory'], cfg, launch['rates'])
    baseline.write_json(LAUNCH, {'call_id': call.object_id, 'contract': cfg, 'reserved_usd': reservation,
                               'worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               'configuration_sha256': hashlib.sha256(cfg_path.read_bytes()).hexdigest()})
    print(json.dumps({'call_id': call.object_id, 'reservation_usd': reservation, 'public_images': 0}))


if __name__ == '__main__':
    launch = json.loads((ROOT / 'launch.json').read_text())
    raw = b''.join(baseline.results.read_file(launch['remote_directory'] + '/can/normal-coverage.json'))
    (ROOT / 'can/normal-coverage.json').write_bytes(raw)
    print(json.dumps(json.loads(raw)['summary'], indent=2))
