"""Repeat the same A10 fit, then complete the last baseline control if repeatable.

This diagnostic never overrides the original rice gate or starts model selection.
Launch with modal run --detach through modal_env.py; run as Python to collect.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import modal
import modal_baseline as worker

app = modal.App('mvi-modal-refit-check', image=worker.image).include(worker.app)
ROOT = worker.REPO / 'reports/studies/modal'
LAUNCH = ROOT / 'refit-check-launch.json'


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1800, volumes=worker.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def repeat_fit(run_path: str, protocol: dict, selected_ids: list[str]) -> dict:
    import numpy as np
    import torch
    from modal_bank_checkpoint import save_fitted_bank

    from inspector.config import deep_merge, load_config
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions
    from inspector.runner import prepare
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    os.chdir('/workspace')
    torch.set_num_threads(4)
    seed_everything(protocol['seed'])
    start = time.perf_counter()
    base, _manifest, identity, original_dir = worker.remote_paths('rice')
    directory = Path(run_path)
    directory.mkdir(parents=True, exist_ok=True)
    cfg = deep_merge(load_config('configs/data/mvtec_ad2.yaml'),
                     load_config('configs/recipes/candidate-v5-component-dinov3hplus.yaml'))
    _, model, indices = prepare(cfg, method='tiled_knn', category='rice', seed=protocol['seed'],
                                data_root=base / 'data', role='development')
    print('rice: repeating the full default-backend fit with the same 313 normals and seed', flush=True)
    model.fit(indices['train'])
    save_fitted_bank(model, directory / 'bank', provenance={'baseline': identity, 'protocol': protocol})
    original_bank = original_dir / 'tiled_knn/bank/bank.npz'
    meta = json.loads((original_bank.parent / 'meta.json').read_text())
    if hash_file(original_bank) != meta['bank_sha256']:
        raise ValueError('original fitted bank checksum changed')
    equality = {}
    with np.load(original_bank, allow_pickle=False) as original, np.load(directory / 'bank/bank.npz', allow_pickle=False) as repeated:
        if set(original.files) != set(repeated.files):
            raise ValueError('repeated bank schema differs')
        for key in original.files:
            equality[key] = bool(np.array_equal(original[key], repeated[key]))
    cached = SplitPredictions.load(original_dir / 'tiled_knn', 'validation')
    samples = {s.rel_id(indices['validation'].root): s for s in indices['validation']}
    errors = []
    for identity_ in selected_ids:
        image = load_image(samples[identity_].image_path)
        current = model.predict_raw(image).raw_map.astype(np.float16).astype(np.float32)
        previous = cached.raw_maps[cached.ids.index(identity_)]
        errors.append(float(np.max(np.abs(current - previous))))
    record = {'status': 'completed', 'category': 'rice', 'identity': identity, 'protocol': protocol,
              'fitted_arrays_equal': equality, 'validation_maximum_absolute_error': max(errors),
              'repeatability_gate': all(equality.values()) and max(errors) == 0.,
              'original_historical_numeric_gate_resolved': False,
              'device': torch.cuda.get_device_name(), 'cudnn_version': torch.backends.cudnn.version(),
              'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
              'seconds': time.perf_counter() - start}
    worker.write_json(directory / 'repeat-fit.json', record)
    worker.results.commit()
    return record


@app.function(cpu=.125, memory=256, timeout=5100, volumes=worker.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(run_path: str, protocol: dict, selected_ids: list[str], wall: dict, rates: dict, history: list[dict]) -> dict:
    directory = Path(run_path)
    directory.mkdir(parents=True, exist_ok=True)
    ledger = directory / 'ledger.jsonl'
    if not ledger.exists():
        ledger.write_text(''.join(json.dumps(e) + '\n' for e in history))
        worker.reserve(ledger, category='controller', action='refit-check',
                       hourly=.125 * rates['cpu_hour_cost'] + .25 * rates['mem_gib_hour_cost'],
                       seconds=5100, cap=protocol['cap_usd'])
    status = {'status': 'running', 'phase': 'repeat_fit', 'original_rice_gate_remains_failed': True,
              'model_research_remains_on_hold': True}

    def persist():
        worker.write_json(directory / 'status.json', status)
        worker.results.commit()

    persist()
    cpu_rate = 4 * rates['cpu_hour_cost'] + 16 * rates['mem_gib_hour_cost']
    gpu_rate = rates['gpu_hour_cost_a10g'] + 4 * rates['cpu_hour_cost'] + 32 * rates['mem_gib_hour_cost']
    try:
        saved = directory / 'repeat-fit.json'
        if saved.exists():
            repeated = json.loads(saved.read_text())
        else:
            worker.reserve(ledger, category='rice', action='diagnostic-refit-check', hourly=gpu_rate,
                           seconds=1800, cap=protocol['cap_usd'])
            persist()
            repeated = repeat_fit.remote(run_path, protocol, selected_ids)
        if not repeated['repeatability_gate']:
            status.update(status='refit_not_repeatable')
            persist()
            return status
        # Complete diagnostic coverage; do not waive the failed rice historical gate.
        for action, hourly, timeout, function, args in (
            ('prepare', cpu_rate, 600, worker.prepare_category,
             ('wallplugs', wall['archive_sha256'], wall['manifest_hash'])),
            ('score', gpu_rate, 1800, worker.score_category, ('wallplugs',)),
            ('evaluate', cpu_rate, 600, worker.evaluate_category, ('wallplugs',)),
        ):
            status['phase'] = 'wallplugs-' + action
            saved = directory / f'wallplugs-{action}.json'
            if saved.exists():
                result = json.loads(saved.read_text())
            else:
                worker.reserve(ledger, category='wallplugs', action=action, hourly=hourly,
                               seconds=timeout, cap=protocol['cap_usd'])
                persist()
                result = function.remote(*args)
                worker.write_json(saved, result)
        status.update(status='baseline_diagnostics_completed', wallplugs_numeric_gate=result['numeric_gate'])
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('M02 belongs to account 1')
    contract = json.loads((worker.REPO / 'configs/experiments/modal/refit-repeat-v1.json').read_text())
    audit = json.loads((ROOT / 'diagnostic/rice-public.json').read_text())
    diagnostic = json.loads((ROOT / 'diagnostic/rice-backends.json').read_text())
    if not audit['provenance_gate'] or diagnostic['backends']['default']['vs_cached_a10']['maximum_absolute_error'] != 0.:
        raise ValueError('resolve provenance or checkpoint restore before repeating fit')
    key = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    run_path = f'/results/diagnostics/rice/refit-repeat-{key}'
    rates = modal.Workspace.from_context().billing.rates()
    rates = {k: float(rates[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g')}
    local = worker.REPO / 'artifacts/modal/baseline'
    wall = next(b for b in json.loads((local / 'bundles.json').read_text()) if b['category'] == 'wallplugs')
    history = [json.loads(line) for line in (local / 'ledger.jsonl').read_text().splitlines()]
    call = pipeline.spawn(run_path, contract, diagnostic['validation_ids'], wall, rates, history)
    worker.write_json(LAUNCH, {'remote_directory': run_path.removeprefix('/results'),
                              'function_call_id': call.object_id, 'protocol': contract})
    print(json.dumps(json.loads(LAUNCH.read_text()), indent=2))


def collect():
    from modal_budget_reconcile import merge_ledger

    launch = json.loads(LAUNCH.read_text())
    directory = launch['remote_directory']

    def read(name):
        return b''.join(worker.results.read_file(f'{directory}/{name}'))

    status = json.loads(read('status.json'))
    worker.write_json(ROOT / 'diagnostic/refit-status.json', status)
    for remote, local in [('repeat-fit.json', ROOT / 'diagnostic/rice-refit-check.json'),
                           *[(f'wallplugs-{a}.json', worker.OUT / f'wallplugs-{a}.json')
                             for a in ('prepare', 'score', 'evaluate')]]:
        try:
            record = json.loads(read(remote))
        except FileNotFoundError:
            continue
        worker.write_json(local, record)
    merge_ledger(worker.REPO / 'artifacts/modal/baseline/ledger.jsonl', read('ledger.jsonl'))
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    collect()
