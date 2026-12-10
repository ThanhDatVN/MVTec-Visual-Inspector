"""Bounded, unchanged published-mask extension to all eight AD2 categories."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from contextlib import suppress
from pathlib import Path

import modal
import modal_baseline as baseline
import modal_round2_mask_composition as composition
import modal_round2_reference as reference
from modal_head_common import fingerprint
from modal_round2_common import reserve_call, retry_failed_controller

app = modal.App('mvi-full-mask-screen', image=reference.image)
ROOT = baseline.REPO / 'reports/studies/modal/full-mask-screen'
LAUNCH = ROOT / 'launch.json'


def record_attempt(directory, lane, stage, seconds, hourly, payload, function):
    baseline.results.reload()
    folder = Path(directory)
    action = stage + '-' + uuid.uuid4().hex[:12]
    cap = payload['contract']['budget']['shared_usd' if lane == 'shared' else 'category_usd']
    ledger = folder / 'lanes' / lane / 'ledger.jsonl'
    reserve_call(ledger, account=1, action=action, hourly=hourly, seconds=seconds, cap=cap)
    baseline.results.commit()
    start = time.perf_counter()
    try:
        result = function(action)
    except Exception as exc:
        baseline.write_json(folder / 'attempts' / f'{action}.json', {
            'status': 'failed', 'lane': lane, 'stage': stage, 'seconds': time.perf_counter() - start,
            'hourly_usd': hourly, 'error_type': type(exc).__name__, 'error': str(exc)[:1000]})
        baseline.results.commit()
        raise
    baseline.write_json(folder / 'attempts' / f'{action}.json', {
        'status': 'completed', 'lane': lane, 'stage': stage, 'seconds': time.perf_counter() - start, 'hourly_usd': hourly})
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare_category(cat, payload, directory, rates):
    reference.checkpoint_volume.reload()
    cfg = {**payload['contract'], 'categories': [cat]}
    result = record_attempt(directory, 'shared', cat + '-prepare', 900, rates['cpu'], payload,
                            lambda _action: reference.prepare_impl({**payload, 'contract': cfg}))
    baseline.write_json(Path(directory) / 'receipts' / f'{cat}-prepare.json', result)
    baseline.results.commit()
    return result


@app.function(gpu='A10', cpu=4, memory=32768, timeout=300, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def check_parity(payload, directory, rates):
    reference.checkpoint_volume.reload()
    result = record_attempt(directory, 'shared', 'parity', 300, rates['gpu'], payload,
                            lambda _action: reference.parity_impl(payload))
    baseline.write_json(Path(directory) / 'receipts/parity.json', result)
    baseline.results.commit()
    return result


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def infer_category(cat, payload, directory, rates):
    reference.checkpoint_volume.reload()
    from inspector.utils.hashing import hash_file

    def run(_action):
        source = Path(directory) / 'reference' / cat / 'inference.json'
        if source.exists():
            row = json.loads(source.read_text())
            if not all(hash_file(source.parent / name) == sha for name, sha in row['files'].items()):
                raise ValueError('completed reference inference changed')
            return row
        prepared = json.loads((Path(directory) / 'receipts' / f'{cat}-prepare.json').read_text())
        for name in ('meta-inference.safetensors', f'{cat}.json', f'{cat}.npz'):
            if hash_file(reference.ASSETS / name) != prepared['files'][name]:
                raise ValueError('prepared asset changed before GPU entry')
        return reference.infer_impl(cat, payload, str(Path(directory) / 'reference'))

    result = record_attempt(directory, cat, cat + '-infer', 1800, rates['gpu'], payload, run)
    baseline.write_json(Path(directory) / 'receipts' / f'{cat}-infer.json', result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def evaluate_category(cat, payload, directory, rates):
    result = record_attempt(directory, cat, cat + '-evaluate', 600, rates['cpu'], payload,
                            lambda _action: reference.evaluate_reference_impl(cat, str(Path(directory) / 'reference')))
    baseline.write_json(Path(directory) / 'receipts' / f'{cat}-evaluate.json', result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def compose_category(cat, payload, directory, rates):
    target = Path(directory) / 'compositions' / cat
    job = {'contract': {**payload['composition_contract'], 'categories': [cat],
                        'budget_usd': payload['contract']['budget']['category_usd']},
           'controls': {cat: payload['controls'][cat]}, 'references': {cat: directory.removeprefix('/results') + '/reference'}}
    result = record_attempt(directory, cat, cat + '-compose', 600, rates['cpu'], payload,
                            lambda action: composition.compare_impl(job, str(target), rates, reservation_action=action))
    baseline.write_json(Path(directory) / 'receipts' / f'{cat}-compose.json', result)
    baseline.results.commit()
    return result


@app.function(cpu=.125, memory=256, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=4, scaledown_window=2, retries=0)
def category_pipeline(cat, payload, directory, rates, retry_failed=False):
    baseline.results.reload()
    folder = Path(directory) / 'lanes' / cat
    folder.mkdir(parents=True, exist_ok=True)
    existing = None
    if (folder / 'status.json').exists():
        existing = json.loads((folder / 'status.json').read_text())
        if existing['status'] == 'completed':
            return existing
    status = {'status': 'running', 'category': cat, 'phase': 'infer', 'promotion': False}
    calls_path = folder / 'calls.json'
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else {}
    if retry_failed_controller(retry_failed, existing) and calls:
        baseline.write_json(folder / ('prior-calls-' + uuid.uuid4().hex[:12] + '.json'), calls)
        calls = {stage: call for stage, call in calls.items()
                 if (Path(directory) / 'receipts' / f'{cat}-{stage}.json').exists()}
    try:
        reserve_call(folder / 'ledger.jsonl', account=1, action='category-controller', hourly=rates['controller'],
                     seconds=7200, cap=payload['contract']['budget']['category_usd'])
        for stage, function in (('infer', infer_category), ('evaluate', evaluate_category), ('compose', compose_category)):
            status['phase'] = stage
            baseline.write_json(folder / 'status.json', status)
            baseline.results.commit()
            receipt = Path(directory) / 'receipts' / f'{cat}-{stage}.json'
            if receipt.exists():
                continue
            if stage not in calls:
                call = function.spawn(cat, payload, directory, rates)
                calls[stage] = call.object_id
                baseline.write_json(calls_path, calls)
                baseline.results.commit()
            modal.FunctionCall.from_id(calls[stage]).get()
            baseline.results.reload()
        status.update(status='completed', phase='matched_masks')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    baseline.write_json(folder / 'status.json', status)
    baseline.results.commit()
    return status


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def statistics(payload, directory, rates):
    def run(_action):
        import cv2
        import numpy as np
        from modal_mask_statistics import paired_object_bootstrap
        from PIL import Image

        from inspector.evaluate import SplitPredictions
        from inspector.utils.hashing import hash_file

        cv2.setNumThreads(4)
        old_folder = Path('/results' + payload['old_composition'])
        old = json.loads((old_folder / 'result.json').read_text())
        if fingerprint(old) != payload['old_composition_identity']:
            raise ValueError('previous four-category result changed')
        all_rows, per_image, audits = {}, {}, {}
        for cat in payload['contract']['all_categories']:
            if cat in payload['contract']['categories']:
                result = json.loads((Path(directory) / 'receipts' / f'{cat}-compose.json').read_text())
                output = Path(directory) / 'compositions' / cat / cat
                reference_root = Path(directory) / 'reference' / cat
                expected = json.loads((Path(directory) / 'receipts' / f'{cat}-evaluate.json').read_text())
            else:
                result, output = old, old_folder / cat
                reference_root = Path('/results' + payload['old_references'][cat]) / cat
                expected = json.loads((reference_root / 'evaluation.json').read_text())
            all_rows[cat], audits[cat] = result['rows'][cat], result['audit'][cat]
            for suffix, digest in audits[cat]['map_files_sha256'].items():
                for policy in ('control', 'candidate'):
                    if hash_file(output / policy / f'test_public.{suffix}') != digest:
                        raise ValueError('continuous-map copy changed')
            data_root = Path('/data/baseline') / cat / 'data'
            pred = SplitPredictions.load(output / 'control', 'test_public', root=data_root)
            ref = SplitPredictions.load(reference_root, 'test_public', root=data_root)
            index = {identity: i for i, identity in enumerate(ref.ids)}
            rows = []
            for i, truth in enumerate(pred.masks()):
                pair = []
                for policy in ('control', 'candidate'):
                    with Image.open(output / policy / 'masks' / f'{i:04d}.png') as im:
                        mask = np.array(im) > 0
                    if mask.shape != truth.shape:
                        raise ValueError('stored mask native shape changed')
                    if policy == 'candidate':
                        with Image.open(reference_root / 'test_public' / f'{index[pred.ids[i]]:04d}.png') as im:
                            canonical = cv2.resize(np.array(im), truth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
                        if not np.array_equal(mask, canonical):
                            raise ValueError('composed mask differs pixelwise from released reference')
                    reject, label = bool(mask.any()), bool(pred.labels[i])
                    pair.append([int(np.sum(mask & truth)), int(np.sum(mask & ~truth)), int(np.sum(~mask & truth)),
                                 int(reject and label), int(reject and not label), int(not reject and label), int(not reject and not label)])
                rows.append(pair)
            got = np.array(rows, dtype=np.int64)
            for j, policy in enumerate(('control', 'candidate')):
                target = all_rows[cat][policy]['all']
                if got[:, j].sum(0).tolist() != target['pixel_counts'] + target['image_counts']:
                    raise ValueError('per-image counts disagree with completed category result')
            for subset in ('all', 'regular', 'shift'):
                if all_rows[cat]['candidate'][subset]['pixel_counts'] != expected['rows'][subset]['pixel_counts']:
                    raise ValueError('candidate counts disagree with independent reference evaluation')
            per_image[cat] = {'ids': pred.ids, 'labels': pred.labels.tolist(), 'counts': rows}
            print(f'{cat}: exact native mask and paired-count audits passed', flush=True)
        bootstrap = paired_object_bootstrap(per_image, **{k: payload['contract']['uncertainty'][k] for k in ('resamples', 'seed')})
        result = {'status': 'completed', 'stage': payload['contract']['stage'], 'rows': all_rows, 'audit': audits,
                  'bootstrap': bootstrap, 'promotion': False, 'historical_rice_gate': 'failed', 'private_submission': False}
        baseline.write_json(Path(directory) / 'per-image-counts.json', per_image)
        baseline.write_json(Path(directory) / 'result.json', result)
        baseline.results.commit()
        return result

    return record_attempt(directory, 'shared', 'statistics', 900, rates['cpu'], payload, run)


@app.function(cpu=.125, memory=256, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates, resume=False):
    baseline.results.reload()
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    previous_status = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else None
    status = {'status': 'running', 'phase': 'prepare', 'promotion': False, 'private_submission': False}
    children_path = folder / 'children.json'
    children = json.loads(children_path.read_text()) if children_path.exists() else {}
    if retry_failed_controller(resume, previous_status):
        baseline.write_json(folder / ('prior-children-' + uuid.uuid4().hex[:12] + '.json'), children)
        children = {cat: call for cat, call in children.items()
                    if (folder / 'lanes' / cat / 'status.json').exists()
                    and json.loads((folder / 'lanes' / cat / 'status.json').read_text())['status'] == 'completed'}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()

    try:
        reserve_call(folder / 'lanes/shared/ledger.jsonl', account=1, action='main-controller', hourly=rates['controller'],
                     seconds=10800, cap=payload['contract']['budget']['shared_usd'])
        persist()
        for cat in payload['contract']['categories']:
            status['phase'] = cat + '-prepare'
            persist()
            if not (folder / 'receipts' / f'{cat}-prepare.json').exists():
                prepare_category.remote(cat, payload, directory, rates)
                baseline.results.reload()
            parity_path = folder / 'receipts/parity.json'
            if not parity_path.exists():
                check_parity.remote(payload, directory, rates)
                baseline.results.reload()
            if not json.loads(parity_path.read_text())['gate']:
                raise ValueError('normal-validation feature parity gate failed')
            if cat not in children:
                call = category_pipeline.spawn(cat, payload, directory, rates, retry_failed=resume)
                children[cat] = call.object_id
                baseline.write_json(children_path, children)
                baseline.results.commit()
        status['phase'] = 'await_four_categories'
        persist()
        states = {cat: modal.FunctionCall.from_id(call).get() for cat, call in children.items()}
        baseline.results.reload()
        if any(row['status'] != 'completed' for row in states.values()):
            raise ValueError('a category did not complete; inspect lane status and retained reservations')
        status['phase'] = 'paired_object_uncertainty'
        persist()
        if not (folder / 'result.json').exists():
            statistics.remote(payload, directory, rates)
        status.update(status='completed', phase='eight_category_development_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1500])
    persist()
    return status


@app.local_entrypoint()
def main(resume: bool = False):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('full-mask screen uses colocated account-1 data')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/released-superadd-full-mask-screen-v1.json').read_text())
    if cfg['budget']['prior_round2_account_planned_cap_usd'] + cfg['budget']['total_usd'] > cfg['budget']['round2_account_usd']:
        raise ValueError('round2 account allocation exceeded')
    receipts = json.loads((reference.SOURCES / 'source-receipts.json').read_text())
    if any(receipts[k] != pin for k, pin in cfg['sources'].items()):
        raise ValueError('upstream source pin changed')
    old_root = baseline.REPO / 'reports/studies/modal/round2'
    old_comp = json.loads((old_root / 'mask-composition-launch.json').read_text())
    old_refs = {}
    for name in ('reference-launch.json', 'reference-screen-launch.json'):
        launch = json.loads((old_root / name).read_text())
        old_refs.update(dict.fromkeys(launch['payload']['contract']['categories'], launch['remote_directory']))
    weights = json.loads((baseline.REPO / 'reports/studies/modal/preparation.json').read_text())['checkpoint_sha256']
    relative = next(k for k in weights if k.endswith('model.safetensors'))
    payload = {'contract': cfg, 'image_checkpoints': True, 'checkpoint': {'path': relative, 'sha256': weights[relative]},
               'controls': {cat: json.loads((baseline.OUT / f'{cat}-evaluate.json').read_text())['identity'] for cat in cfg['all_categories']},
               'composition_contract': json.loads((baseline.REPO / 'configs/experiments/modal/released-mask-composition-v1.json').read_text()),
               'old_composition': old_comp['remote_directory'],
               'old_composition_identity': fingerprint(json.loads((old_root / 'mask-composition/result.json').read_text())),
               'old_references': old_refs,
               'worker_sha256': {p: hashlib.sha256((baseline.REPO / 'scripts' / p).read_bytes()).hexdigest() for p in
                                ('modal_full_mask_screen.py', 'modal_round2_reference.py', 'modal_round2_mask_composition.py', 'modal_mask_statistics.py')}}
    workspace = modal.Workspace.from_context()
    if float(workspace.billing.summary().metered_cost) + cfg['budget']['total_usd'] > cfg['budget']['account_main_usd']:
        raise ValueError('account main cap would be exceeded')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .25 * mem}
    revisions = payload['worker_sha256']
    if resume:
        old = json.loads(LAUNCH.read_text())
        if old['payload']['contract'] != cfg:
            raise ValueError('resume cannot change the frozen protocol')
        baseline.write_json(ROOT / 'launch-history' / f"{old['function_call_id']}.json", old)
        payload = old['payload']
        directory = '/results' + old['remote_directory']
    else:
        directory = '/results/full-mask-screen/' + fingerprint(payload)[:20]
    call = pipeline.spawn(payload, directory, rates, resume=resume)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'function_call_id': call.object_id,
                               'payload': payload, 'rates': rates, 'execution_worker_sha256': revisions,
                               'resume': resume})
    print(json.dumps({'directory': directory, 'call_id': call.object_id, 'cap_usd': cfg['budget']['total_usd']}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    directory = launch['remote_directory']
    paths = ['status.json', 'result.json', 'per-image-counts.json', 'children.json', 'receipts/parity.json', 'lanes/shared/ledger.jsonl']
    for cat in launch['payload']['contract']['categories']:
        paths.extend(f'receipts/{cat}-{stage}.json' for stage in ('prepare', 'infer', 'evaluate', 'compose'))
        paths.extend((f'lanes/{cat}/status.json', f'lanes/{cat}/ledger.jsonl'))
    with suppress(FileNotFoundError):
        paths.extend('attempts/' + Path(entry.path).name for entry in baseline.results.listdir(directory + '/attempts'))
    for path in paths:
        try:
            raw = b''.join(baseline.results.read_file(directory + '/' + path))
        except FileNotFoundError:
            continue
        if path.endswith('.jsonl'):
            target = baseline.REPO / 'artifacts/modal/full-mask-screen' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        else:
            baseline.write_json(ROOT / path, json.loads(raw))
    print((ROOT / 'status.json').read_text())
