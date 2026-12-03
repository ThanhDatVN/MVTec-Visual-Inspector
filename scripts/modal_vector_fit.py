"""Durable, budgeted, original-separated scalar/vector training on account 3."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import suppress
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_pilot import cache
from modal_round2_common import reserve_call, retry_failed_controller
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-vector-residual-fit', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/vector-residual-fit'
LAUNCH = ROOT / 'launch.json'


def source_gate(payload):
    for name, expected in payload['worker_sources'].items():
        if hashlib.sha256((Path('/workspace/scripts') / name).read_bytes()).hexdigest() != expected:
            raise ValueError('registered feature/training source changed: ' + name)


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare(payload, directory, rates):
    def run():
        from inspector.data import load_category
        from inspector.utils.hashing import hash_file, hash_object

        baseline.data.reload()
        cache.reload()
        smoke = json.loads(Path('/results' + payload['smoke_directory'] + '/smoke.json').read_text())
        if smoke['status'] != 'completed' or smoke['test_images_opened'] or smoke['optimizer_steps']:
            raise ValueError('full-dimensional normal smoke has not passed')
        for weight in ('hf', 'wrn'):
            path = Path('/cache') / payload[weight]['cache_path']
            if hash_file(path) != payload[weight]['sha256']:
                raise ValueError('M01 pinned checkpoint differs')
        rows = {}
        for cat, manifest in payload['manifests'].items():
            if hash_object({k: v for k, v in manifest.items() if k != 'manifest_hash'}) != manifest['manifest_hash']:
                raise ValueError('source manifest body changed')
            selected = {i for group in payload['partitions'][cat].values() for i in group}
            root = Path(payload['roots'][cat])
            for entry in manifest['entries']:
                if entry['split'] == 'train' and entry['id'] not in selected:
                    continue
                for name, digest in (('id', 'sha256'), ('mask', 'mask_sha256')):
                    if entry[name] and hash_file(root / entry[name]) != entry[digest]:
                        raise ValueError('selected public data checksum differs')
            index = load_category(root, cat, layout='mvtec_ad2')
            for split in ('validation', 'test_public'):
                if index[split].manifest()['manifest_sha256'] != manifest['content_manifests'][split]:
                    raise ValueError('full public/validation manifest differs')
            groups = payload['partitions'][cat]
            if sum(map(len, groups.values())) != len(selected) or len(selected) != 96:
                raise ValueError('original roles overlap')
            rows[cat] = {'selected_normals': len(selected), 'role_sizes': {k: len(v) for k, v in groups.items()},
                         'validation': len(index['validation']), 'public': len(index['test_public'])}
        row = {'status': 'prepared', 'categories': rows, 'test_features_opened': 0,
               'note': 'Public pixels are staged/checksummed only; no training function consumes public files.'}
        baseline.write_json(Path(directory) / 'prepare.json', row)
        baseline.results.commit()
        return row
    return attempt(payload, directory, 'prepare', 900, rates['cpu'], run)


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1200, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def build_cache(cat, payload, directory, rates):
    from modal_vector_fit_features import build

    source_gate(payload)
    row = attempt(payload, directory, cat + '-cache', 1200, rates['gpu'], lambda: build(cat, payload, directory))
    baseline.write_json(Path(directory) / f'{cat}-cache.json', row)
    baseline.results.commit()
    return row


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1500, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def train_heads(cat, payload, directory, rates):
    from modal_vector_fit_training import train

    source_gate(payload)
    row = attempt(payload, directory, cat + '-train', 1500, rates['gpu'], lambda: train(cat, payload, directory))
    baseline.write_json(Path(directory) / f'{cat}-train.json', row)
    baseline.results.commit()
    return row


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1500, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def infer(cat, payload, directory, rates):
    from modal_vector_fit_training import infer_public

    source_gate(payload)
    row = attempt(payload, directory, cat + '-infer', 1500, rates['gpu'], lambda: infer_public(cat, payload, directory))
    baseline.write_json(Path(directory) / f'{cat}-infer.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def evaluate_category(cat, payload, directory, rates):
    from modal_vector_fit_evaluation import evaluate

    source_gate(payload)
    row = attempt(payload, directory, cat + '-evaluate', 600, rates['cpu'], lambda: evaluate(cat, payload, directory))
    baseline.write_json(Path(directory) / f'{cat}-evaluate.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=512, timeout=21600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates, resume=False):
    baseline.results.reload()
    folder = Path(directory)
    previous = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else None
    if previous and previous['status'] == 'completed':
        return previous
    calls_path = folder / 'calls.json'
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else {}
    if retry_failed_controller(resume, previous):
        baseline.write_json(folder / ('prior-calls-' + uuid.uuid4().hex[:12] + '.json'), calls)
        calls = {}
    status = {'status': 'running', 'phase': 'await_prepare', 'promotion': False}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()

    def invoke(stage, function, cat=None):
        path = folder / f'{stage}.json'
        if path.exists():
            return json.loads(path.read_text())
        status['phase'] = stage
        persist()
        if stage not in calls:
            call = function.spawn(cat, payload, directory, rates) if cat else function.spawn(payload, directory, rates)
            calls[stage] = call.object_id
            baseline.write_json(calls_path, calls)
            baseline.results.commit()
        modal.FunctionCall.from_id(calls[stage]).get()
        baseline.results.reload()
        return json.loads(path.read_text())

    try:
        reserve_call(folder / 'ledger.jsonl', account=3, action='controller-' + uuid.uuid4().hex[:12],
                     hourly=rates['controller'], seconds=21600, cap=payload['contract']['budget_usd'])
        persist()
        invoke('prepare', prepare)
        rows = {}
        for cat in payload['contract']['categories']:
            invoke(cat + '-cache', build_cache, cat)
            fit = invoke(cat + '-train', train_heads, cat)
            if not fit['calibration_passed']:
                rows[cat] = {'status': 'stopped_calibration', 'training': fit, 'public_images_opened': 0}
                continue
            invoke(cat + '-infer', infer, cat)
            rows[cat] = invoke(cat + '-evaluate', evaluate_category, cat)
        baseline.write_json(folder / 'result.json', {'status': 'completed', 'categories': rows,
                                                    'all_calibration_passed': all(r.get('status') != 'stopped_calibration' for r in rows.values()),
                                                    'promotion': False})
        status.update(status='completed', phase='trained_vector_development_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            h.update(block)
    return h.hexdigest()


@app.local_entrypoint()
def main(action: str = 'prepare', resume: bool = False):
    from modal_vector_residual_model import roles

    if os.environ.get('MVI_MODAL_ACCOUNT') != '3' or action not in ('prepare', 'run'):
        raise ValueError('use account 3 and action prepare/run')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/vector-residual-fit-v1.json').read_text())
    if cfg['budget_usd'] + cfg['prior_smoke_cap_usd'] > cfg['parent_vector_cap_usd']:
        raise ValueError('vector family cap exceeded')
    if cfg['parent_vector_cap_usd'] + cfg['prior_native_cap_usd'] > cfg['round2_account_allocation_usd']:
        raise ValueError('workspace allocation exceeded')
    prior = json.loads((baseline.REPO / 'reports/studies/modal/vector-residual-smoke/launch.json').read_text())
    weight = prior['payload']
    payload = {'contract': cfg, 'hf': weight['hf'], 'wrn': {**weight['wrn'], 'cache_path': 'torch/hub/checkpoints/' + weight['wrn']['filename']},
               'smoke_directory': prior['remote_directory'], 'partitions': {}, 'manifests': {},
               'roots': {c: ('/data/vector-residual-fit/raw' if c == 'can' else f'/data/native-cnn/{c}/data') for c in cfg['categories']}}
    full_root = baseline.REPO / 'reports/studies/modal/full-mask-screen'
    full = json.loads((full_root / 'result.json').read_text())
    paired = json.loads((full_root / 'per-image-counts.json').read_text())
    payload['anchor'] = {c: full['rows'][c]['control'] for c in cfg['categories']}
    payload['anchor_counts'] = {c: {**paired[c], 'counts': [r[0] for r in paired[c]['counts']]} for c in cfg['categories']}
    for cat in cfg['categories']:
        manifest = json.loads((baseline.REPO / 'artifacts/modal/baseline' / f'{cat}.json').read_text())
        if fingerprint({k: v for k, v in manifest.items() if k != 'manifest_hash'}) != manifest['manifest_hash']:
            raise ValueError('local manifest changed')
        payload['manifests'][cat] = manifest
        payload['partitions'][cat] = roles([r['id'] for r in manifest['entries'] if r['split'] == 'train' and r['label'] == 0], cat)
    workspace = modal.Workspace.from_context()
    if float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('workspace main cap exceeded')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .5 * mem}
    t = cfg['timeouts']
    planned = rates['cpu'] * (t['prepare'] + 30 + 3 * (t['evaluate'] + 30)) / 3600 + rates['controller'] * (t['controller'] + 30) / 3600
    planned += 3 * rates['gpu'] * sum(t[k] + 30 for k in ('cache', 'train', 'infer')) / 3600
    if planned > cfg['budget_usd']:
        raise ValueError('worst-case live-rate reservations exceed the registered cap')
    directory = '/results/vector-residual-fit/' + fingerprint(payload)[:20]
    old = json.loads(LAUNCH.read_text()) if LAUNCH.exists() else None
    if action == 'prepare':
        selected = {i for group in payload['partitions']['can'].values() for i in group}
        with baseline.data.batch_upload(force=True) as upload:
            for row in payload['manifests']['can']['entries']:
                if row['split'] == 'train' and row['id'] not in selected:
                    continue
                for name, sha in (('id', 'sha256'), ('mask', 'mask_sha256')):
                    if row[name]:
                        local = baseline.REPO / 'data/raw/mvtec_ad2' / row[name]
                        if digest(local) != row[sha]:
                            raise ValueError('local can file differs from source manifest')
                        upload.put_file(local, '/vector-residual-fit/raw/' + row[name])
        call = prepare.spawn(payload, directory, rates)
    else:
        if not old or old['remote_directory'] != directory.removeprefix('/results'):
            raise ValueError('run must reuse the exact prepared input identity')
        sources = ('modal_vector_residual_model.py', 'modal_vector_fit_common.py', 'modal_vector_fit_features.py',
                   'modal_vector_fit_training.py', 'modal_vector_fit_evaluation.py')
        payload['worker_sources'] = {p: digest(baseline.REPO / 'scripts' / p) for p in sources}
        baseline.write_json(ROOT / 'launch-history' / (old['function_call_id'] + '.json'), old)
        if resume:
            payload = old['payload']
        call = pipeline.spawn(payload, directory, rates, resume=resume)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'function_call_id': call.object_id,
                               'payload': payload, 'rates': rates, 'action': action, 'execution_worker_sha256': digest(__file__)})
    print(json.dumps({'action': action, 'call_id': call.object_id, 'cap_usd': cfg['budget_usd'], 'planned_reservations_usd': planned}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    directory = launch['remote_directory']
    paths = ['status.json', 'prepare.json', 'result.json', 'ledger.jsonl']
    paths.extend(f'{c}-{s}.json' for c in launch['payload']['contract']['categories'] for s in ('cache', 'train', 'infer', 'evaluate'))
    with suppress(FileNotFoundError):
        paths.extend('attempts/' + Path(e.path).name for e in baseline.results.listdir(directory + '/attempts'))
    for name in paths:
        try:
            raw = b''.join(baseline.results.read_file(directory + '/' + name))
        except FileNotFoundError:
            continue
        target = baseline.REPO / 'artifacts/modal/vector-residual-fit/ledger.jsonl' if name.endswith('.jsonl') else ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print(json.dumps({'prepared': (ROOT / 'prepare.json').exists(), 'status': json.loads((ROOT / 'status.json').read_text()) if (ROOT / 'status.json').exists() else 'preparing'}))
