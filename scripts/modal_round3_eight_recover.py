"""I/O-only preparation revision; reuse untouched R20 numerical workers and slots."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
import modal_round3_eight as original
from modal_round2_common import frozen_baseline_paths, reserve_call

app = modal.App('mvi-round3-eight-recovery', image=baseline.image)
app.include(original.app)
ROOT = original.ROOT


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare_revision(payload, directory, hourly, execution):
    def run():
        import time
        from concurrent.futures import ThreadPoolExecutor

        from modal_pilot import cache

        from inspector.utils.hashing import hash_file

        if hash_file('/workspace/scripts/modal_round3_eight_recover.py') != execution['source_sha256']:
            raise ValueError('preparation revision source changed')
        baseline.data.reload()
        cache.reload()
        started = time.perf_counter()
        # R15 already streamed and SHA-verified this exact pinned CAS blob.
        # No job writes the checkpoint after that completed, audited preflight.
        prepared = payload['prepared']
        weight = Path(prepared['checkpoint'])
        if weight.stat().st_size != prepared['bytes'] or weight.resolve().name != prepared['resolved_blob_name']:
            raise ValueError('R15-verified checkpoint location/size changed')
        prior = json.loads((Path('/results') / execution['preflight_directory'].lstrip('/') / 'prepare.json').read_text())
        if prior['prepared'] != prepared:
            raise ValueError('verified R15 checkpoint receipt differs')
        checks, rows = {}, {}
        wrn = Path('/cache/torch/hub/checkpoints') / payload['checkpoint']['filename']
        checks[str(wrn)] = payload['checkpoint']['sha256']
        for cat in payload['contract']['categories']:
            base, manifest, _, frozen = frozen_baseline_paths(cat, payload['controls'][cat])
            if manifest != payload['manifests'][cat]:
                raise ValueError('local/remote manifests differ')
            selected = set(payload['normal_ids'][cat])
            consumed = [r for r in manifest['entries'] if r['id'] in selected or r['split'] in ('validation', 'test_public')]
            for row in consumed:
                checks[str(base / 'data' / row['id'])] = row['sha256']
                if row['mask']:
                    checks[str(base / 'data' / row['mask'])] = row['mask_sha256']
            scored = json.loads((frozen / 'scored.json').read_text())
            files = {n: h for n, h in scored['files'].items() if n.startswith('tiled_knn/')}
            if not files:
                raise ValueError('no frozen DINO supplier files')
            checks.update({str(frozen / n): h for n, h in files.items()})
            rows[cat] = {'frozen_directory': str(frozen), 'dino_files': files, 'normal_ids': payload['normal_ids'][cat],
                         'verified_manifest': manifest['manifest_hash'], 'consumed_rgb_files': len(consumed)}

        def verify(item):
            path, sha = item
            if hash_file(path) != sha:
                raise ValueError('consumed source checksum mismatch: ' + path)
            return path

        with ThreadPoolExecutor(max_workers=8) as pool:
            verified_files = list(pool.map(verify, checks.items()))
        row = {'status': 'prepared', 'categories': rows, 'prepared': prepared, 'new_public_features_opened': 0,
               'revision': execution['revision'], 'verified_consumed_files': len(verified_files), 'seconds': time.perf_counter() - started,
               'weight_sha_provenance': {'source': execution['preflight_directory'] + '/prepare.json',
                                         'sha256': prepared['sha256'], 'same_cas_path_size_verified': True},
               'unused_training_originals_skipped': True, 'all_consumed_rgb_gt_and_dino_blobs_rehashed': True}
        baseline.write_json(Path(directory) / 'prepare.json', row)
        baseline.results.commit()
        return row
    return original.attempt(payload, directory, 'prepare-recovery', 600, hourly, run)


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def recover(payload, directory, rates, execution):
    baseline.results.reload()
    folder = Path(directory)
    if any((folder / 'started' / (c + '-cnn-validation.json')).exists() for c in payload['contract']['categories']):
        raise ValueError('recovery requires all numerical slots to be unused')
    reserve_call(folder / 'ledger.jsonl', account=1, action='recovery-controller', hourly=rates['controller'], seconds=3600, cap=14)
    reserve_call(folder / 'ledger.jsonl', account=1, action='prepare-recovery', hourly=rates['cpu'], seconds=600, cap=14)
    baseline.results.commit()
    # The following orchestration is an exact copy of the original pipeline after
    # reservation, replacing only the prepare call. Numerical slots remain unique.
    return run_registered_stages(payload, directory, rates, execution)


def run_registered_stages(payload, directory, rates, execution):
    folder, cfg = Path(directory), payload['contract']
    status, calls = {'status': 'running', 'phase': 'prepare'}, {}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.write_json(folder / 'calls.json', calls)
        baseline.results.commit()

    def batch(function, stage, arguments):
        status['phase'] = stage
        invocations = []
        for cat, args in arguments:
            invocation = function.spawn(*args)
            calls[cat + '-' + stage] = invocation.object_id
            invocations.append((cat, invocation))
        persist()
        output = {}
        errors = []
        for cat, invocation in invocations:
            try:
                output[cat] = invocation.get()
            except Exception as exc:
                errors.append(cat + ': ' + str(exc)[:400])
        baseline.results.reload()
        if errors:
            raise RuntimeError('; '.join(errors))
        return output

    try:
        persist()
        prepare_revision.remote(payload, directory, rates['cpu'], execution)
        baseline.results.reload()
        batch(original.cnn, 'cnn-normal', [(c, (c, 'validation', payload, directory, rates['cnn'])) for c in cfg['categories']])
        normals = batch(original.normal, '7b-normal', [(c, (c, payload, directory, rates['gpu'])) for c in cfg['categories']])
        if not all(r['passed'] for r in normals.values()):
            status.update(status='completed', phase='stopped_normal_gate')
            persist()
            return status
        batch(original.cnn, 'cnn-public', [(c, (c, 'test_public', payload, directory, rates['cnn'])) for c in cfg['categories']])
        batch(original.public, '7b-public', [(c, (c, payload, directory, rates['gpu'])) for c in cfg['categories']])
        rows = batch(original.score, 'score', [(c, (c, payload, directory, rates['cpu'])) for c in cfg['categories']])
        from modal_pca_native_fusion_report import decision

        gate_rows = {c: {'control': r['aupro_005']['control'], 'candidate': r['aupro_005']['bounded']} for c, r in rows.items()}
        replay_passed = all(r['control_replay']['passed'] for r in rows.values() if r['control_replay'] is not None)
        primary = decision({'replay_passed': replay_passed, 'categories': gate_rows}, cfg)
        result = {'status': 'completed', 'categories': rows, 'primary_gate': primary,
                  'control_replay_passed': replay_passed, 'public_role': cfg['public_role'],
                  'historical_rice_gate': 'FAIL, unchanged; not a v6 reproduction', 'top100_established': False, 'production_promotion': False}
        baseline.write_json(folder / 'result.json', result)
        status.update(status='completed', phase='eight_category_result')
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1800])
    persist()
    return status

@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('use account1')
    launch = json.loads((ROOT / 'launch.json').read_text())
    status = json.loads((ROOT / 'status.json').read_text())
    final = json.loads((ROOT / 'final-billing-and-apps.json').read_text())
    if status['status'] != 'failed' or status['phase'] != 'prepare' or any(int(a['tasks']) for a in final['apps']):
        raise ValueError('inspect/stop original preparation failure first')
    preflight = json.loads((baseline.REPO / 'reports/studies/modal/round3-eight-preflight/launch.json').read_text())
    execution = {'revision': 'parallel-consumed-checks-with-R15-weight-provenance-v1',
                 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'preflight_directory': preflight['remote_directory'],
                 'original_call_id': launch['call_id'], 'new_gpu_calls_before_preparation': 0,
                 'model_maps_metrics_parameters_changed': False}
    held = json.loads((ROOT / 'budget-ledger.json').read_text())['held_reservations_usd']
    rates = launch['rates']
    additional = rates['controller'] * 3630 / 3600 + rates['cpu'] * 630 / 3600
    if held + additional > 14 or (ROOT / 'execution-recovery.json').exists():
        raise ValueError('recovery does not fit original cap or already launched')
    archive = ROOT / 'execution-recovery'
    archive.mkdir(parents=True, exist_ok=True)
    for name in ('launch.json', 'status.json', 'final-billing-and-apps.json', 'budget-ledger.json'):
        (archive / ('initial-' + name)).write_bytes((ROOT / name).read_bytes())
    baseline.write_json(ROOT / 'execution-recovery.json', {**execution, 'additional_reserved_usd': additional, 'total_held_after_usd': held + additional})
    invocation = recover.spawn(launch['payload'], '/results' + launch['remote_directory'], rates, execution)
    launch.update(call_id=invocation.object_id, execution_sources={'modal_round3_eight_recover.py': execution['source_sha256']}, execution_revision=execution['revision'])
    baseline.write_json(ROOT / 'launch.json', launch)
    print(json.dumps({'call_id': invocation.object_id, 'additional_usd': additional, 'held_usd': held + additional}))
