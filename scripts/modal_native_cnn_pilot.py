"""Matched native-resolution WRN50 layer2 pilot, isolated to account 3."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import reserve_call, retry_failed_controller

app = modal.App('mvi-native-cnn-pilot', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/native-cnn-pilot'
LAUNCH = ROOT / 'launch.json'


def attempt(payload, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    action = stage + '-' + uuid.uuid4().hex[:12]
    reserve_call(Path(directory) / 'ledger.jsonl', account=3, action=action, hourly=hourly,
                 seconds=seconds, cap=payload['contract']['budget_usd'])
    baseline.results.commit()
    start = time.perf_counter()
    try:
        result = function()
        status, error = 'completed', None
    except Exception as exc:
        result, status, error = None, 'failed', f'{type(exc).__name__}: {str(exc)[:1000]}'
    baseline.write_json(Path(directory) / 'attempts' / f'{action}.json', {
        'status': status, 'stage': stage, 'seconds': time.perf_counter() - start, 'hourly_usd': hourly, 'error': error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return result


@app.function(cpu=4, memory=16384, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare(payload, directory, rates):
    def run():
        import urllib.request

        from modal_public_data import RangeReader, extract_public, public_files

        from inspector.data import load_category
        from inspector.utils.hashing import hash_file, hash_object

        baseline.data.reload()
        from modal_pilot import cache
        cache.reload()
        target = Path('/cache/torch/hub/checkpoints') / payload['checkpoint']['filename']
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            temporary = target.with_suffix('.partial')
            with urllib.request.urlopen(payload['checkpoint']['url'], timeout=90) as source, temporary.open('wb') as dest:
                while block := source.read(8 << 20):
                    dest.write(block)
            temporary.replace(target)
        if hash_file(target) != payload['checkpoint']['sha256']:
            raise ValueError('WRN checkpoint differs from M01 pin')
        rows = {}
        for cat in payload['contract']['categories']:
            manifest = payload['manifests'][cat]
            if hash_object({k: v for k, v in manifest.items() if k != 'manifest_hash'}) != manifest['manifest_hash']:
                raise ValueError('data manifest changed')
            root = Path('/data/native-cnn') / cat / 'data'
            wanted = public_files(manifest)
            if any(not (root / p).is_file() or hash_file(root / p) != sha for p, sha in wanted.items()):
                with RangeReader(manifest['source_archive']['url']) as stream:
                    extract_public(stream, root, wanted, lambda n, cat=cat: print(f'{cat}: verified {n} public files', flush=True))
            index = load_category(root, cat, layout='mvtec_ad2')
            actual = {s: index[s].manifest()['manifest_sha256'] for s in ('train', 'validation', 'test_public')}
            if actual != manifest['content_manifests'] or index['train'].n_anomalous:
                raise ValueError('public data identity or normal-only fitting constraint failed')
            for relative, sha in payload['imports'][cat]['files'].items():
                if hash_file(Path('/data/native-cnn-import') / relative) != sha:
                    raise ValueError('frozen DINO import checksum mismatch')
            rows[cat] = {'content_manifests': actual, 'counts': {s: len(index[s]) for s in actual}}
        baseline.data.commit()
        cache.commit()
        row = {'status': 'prepared', 'categories': rows, 'checkpoint_sha256': payload['checkpoint']['sha256']}
        baseline.write_json(Path(directory) / 'prepare.json', row)
        baseline.results.commit()
        return row

    return attempt(payload, directory, 'prepare', 1800, rates['cpu'], run)


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1800, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def score_category(cat, payload, directory, rates):
    from modal_native_cnn_training import run
    from modal_pilot import cache

    baseline.data.reload()
    cache.reload()
    result = attempt(payload, directory, cat + '-gpu', 1800, rates['gpu'], lambda: run(cat, payload, directory))
    baseline.write_json(Path(directory) / f'{cat}-inference.json', result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def evaluate_category(cat, payload, directory, rates):
    from modal_native_cnn_evaluation import evaluate_category as compute

    baseline.data.reload()
    result = attempt(payload, directory, cat + '-evaluate', 900, rates['cpu'], lambda: compute(cat, payload, directory))
    baseline.write_json(Path(directory) / f'{cat}-evaluate.json', result)
    baseline.results.commit()
    return result


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates, prepare_call_id, resume=False):
    baseline.results.reload()
    folder = Path(directory)
    previous = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else None
    if previous and previous['status'] == 'completed':
        return previous
    calls_path = folder / 'calls.json'
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else {}
    if retry_failed_controller(resume, previous):
        baseline.write_json(folder / ('prior-calls-' + uuid.uuid4().hex[:12] + '.json'), calls)
        calls = {stage: call for stage, call in calls.items() if (folder / f'{stage}.json').exists()}
    status = {'status': 'running', 'phase': 'prepare', 'promotion': False}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()

    try:
        reserve_call(folder / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'],
                     seconds=10800, cap=payload['contract']['budget_usd'])
        persist()
        if not (folder / 'prepare.json').exists():
            modal.FunctionCall.from_id(prepare_call_id).get()
            baseline.results.reload()
        if not (folder / 'prepare.json').exists():
            raise ValueError('prepared data receipt is missing')
        for cat in payload['contract']['categories']:
            for suffix, function in (('inference', score_category), ('evaluate', evaluate_category)):
                stage = cat + '-' + suffix
                status['phase'] = stage
                persist()
                if (folder / f'{stage}.json').exists():
                    continue
                if stage not in calls:
                    call = function.spawn(cat, payload, directory, rates)
                    calls[stage] = call.object_id
                    baseline.write_json(calls_path, calls)
                    baseline.results.commit()
                modal.FunctionCall.from_id(calls[stage]).get()
                baseline.results.reload()
        from modal_mask_statistics import paired_object_bootstrap

        categories = {cat: json.loads((folder / f'{cat}-evaluate.json').read_text()) for cat in payload['contract']['categories']}
        bootstrap = paired_object_bootstrap({cat: row['paired_counts'] for cat, row in categories.items()},
                                            resamples=payload['contract']['evaluation']['paired_object_resamples'],
                                            seed=payload['contract']['evaluation']['bootstrap_seed'])
        baseline.write_json(folder / 'result.json', {'status': 'completed', 'stage': payload['contract']['stage'],
                                                     'categories': categories, 'bootstrap': bootstrap, 'promotion': False})
        status.update(status='completed', phase='native_cnn_paired_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(action: str = 'prepare', resume: bool = False):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('native CNN pilot is isolated to account 3')
    if action not in ('prepare', 'run'):
        raise ValueError('only prepare and the frozen paired run are supported')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/native-cnn-pilot-v1.json').read_text())
    inputs = baseline.REPO / 'artifacts/research/native-cnn/imports/import-receipt.json'
    weights = json.loads((baseline.REPO / 'reports/studies/modal/preparation.json').read_text())['checkpoint_sha256']
    filename = 'wide_resnet50_2-95faca4d.pth'
    payload = {'contract': cfg, 'checkpoint': {'filename': filename, 'url': 'https://download.pytorch.org/models/' + filename,
                                              'sha256': weights['torch/hub/checkpoints/' + filename]},
               'manifests': {cat: json.loads((baseline.REPO / 'artifacts/modal/baseline' / f'{cat}.json').read_text()) for cat in cfg['categories']},
               'imports': json.loads(inputs.read_text())}
    w = modal.Workspace.from_context()
    if float(w.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('account main cap would be exceeded')
    live = w.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .5 * mem}
    directory = '/results/native-cnn-pilot/' + fingerprint(payload)[:20]
    old = json.loads(LAUNCH.read_text()) if LAUNCH.exists() else None
    if action == 'prepare':
        call = prepare.spawn(payload, directory, rates)
        prepare_id = call.object_id
    else:
        if not old or old['remote_directory'] != directory.removeprefix('/results'):
            raise ValueError('run must reuse the exact prepared input identity')
        prepare_id = old.get('prepare_function_call_id', old['function_call_id'])
        source = baseline.REPO / 'scripts/modal_native_cnn_training.py'
        payload['model_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        full = json.loads((baseline.REPO / 'reports/studies/modal/full-mask-screen/result.json').read_text())
        payload['anchor'] = {cat: full['rows'][cat]['control'] for cat in cfg['categories']}
        if resume:
            payload = old['payload']
        baseline.write_json(ROOT / 'launch-history' / f"{old['function_call_id']}.json", old)
        call = pipeline.spawn(payload, directory, rates, prepare_id, resume=resume)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'function_call_id': call.object_id,
                               'payload': payload, 'rates': rates, 'action': action,
                               'prepare_function_call_id': prepare_id,
                               'execution_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(json.dumps({'directory': directory, 'call_id': call.object_id, 'action': action, 'cap_usd': cfg['budget_usd']}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    directory = launch['remote_directory']
    paths = ['prepare.json', 'status.json', 'result.json', 'ledger.jsonl']
    paths.extend(f'{cat}-{stage}.json' for cat in launch['payload']['contract']['categories'] for stage in ('inference', 'evaluate'))
    try:
        paths.extend('attempts/' + Path(e.path).name for e in baseline.results.listdir(directory + '/attempts'))
    except FileNotFoundError:
        paths.append('no-attempts.json')
    for name in paths:
        try:
            raw = b''.join(baseline.results.read_file(directory + '/' + name))
        except FileNotFoundError:
            continue
        if name.endswith('.jsonl'):
            target = baseline.REPO / 'artifacts/modal/native-cnn-pilot' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        else:
            baseline.write_json(ROOT / name, json.loads(raw))
    print(json.dumps({'prepared': (ROOT / 'prepare.json').exists(), 'action': launch['action']}))
