"""Account1 already holds eight public datasets; profile normal geometry first."""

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
from modal_round2_common import normal_selection, reserve_call

app = modal.App('mvi-round3-eight-preflight', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/round3-eight-preflight'


def attempt(payload, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    action = stage + '-' + uuid.uuid4().hex[:10]
    reserve_call(Path(directory) / 'ledger.jsonl', account=1, action=action, hourly=hourly, seconds=seconds, cap=payload['contract']['budget_usd'])
    baseline.results.commit()
    started = time.perf_counter()
    try:
        row = function()
        state, error = 'completed', None
    except Exception as exc:
        row, state, error = None, 'failed', str(exc)[:1000]
    baseline.write_json(Path(directory) / 'attempts' / (action + '.json'), {'stage': stage, 'status': state,
                        'seconds': time.perf_counter() - started, 'hourly_usd': hourly, 'error': error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return row


@app.function(cpu=4, memory=8192, timeout=900, volumes=baseline.mounts, max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def prepare(payload, directory, hourly):
    def run():
        from huggingface_hub import hf_hub_download
        from modal_pilot import cache
        from PIL import Image

        from inspector.utils.hashing import hash_file

        cfg = payload['contract']
        baseline.data.reload()
        cache.reload()
        weight = Path(hf_hub_download(cfg['checkpoint_repository'], 'model.safetensors', revision=cfg['checkpoint_revision'], cache_dir='/cache/hf/hub', token=False))
        if weight.stat().st_size != cfg['checkpoint_bytes'] or hash_file(weight) != cfg['checkpoint_sha256']:
            raise ValueError('pinned checkpoint mismatch')
        canonical = Path('/cache') / weight.resolve().relative_to(Path('/cache').resolve())
        profiles = {}
        for cat in cfg['categories']:
            root = Path('/data/baseline') / cat / 'data'
            entries = payload['manifests'][cat]['entries']
            ids = normal_selection([r['id'] for r in entries if r['split'] == 'train'], cat, 0, 64)
            allowed = [r for r in entries if r['id'] in ids or r['split'] == 'validation']
            sizes = []
            for row in allowed:
                path = root / row['id']
                if row['label'] or hash_file(path) != row['sha256']:
                    raise ValueError('normal preflight data mismatch')
                with Image.open(path) as image:
                    sizes.append({'id': row['id'], 'native': list(image.size), 'sha256': row['sha256']})
            largest = max(sizes, key=lambda r: r['native'][0] * r['native'][1])
            profiles[cat] = {'normal_ids': ids, 'normal_sizes': sizes, 'largest': largest}
        row = {'status': 'prepared', 'prepared': {'checkpoint': str(canonical), 'bytes': weight.stat().st_size,
               'resolved_blob_name': weight.resolve().name, 'sha256': cfg['checkpoint_sha256']}, 'categories': profiles,
               'test_images_opened': 0}
        cache.commit()
        baseline.write_json(Path(directory) / 'prepare.json', row)
        baseline.results.commit()
        return {'status': 'prepared'}
    return attempt(payload, directory, 'prepare', 900, hourly, run)


@app.function(gpu='A100-80GB', cpu=4, memory=65536, timeout=500, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def profile(payload, directory, hourly):
    def run():
        import torch
        from modal_dinov3_7b_maps import features, setup

        from inspector.data.transforms import load_image
        from inspector.utils.hashing import hash_file

        prepared = json.loads((Path(directory) / 'prepare.json').read_text())
        model = setup({'sources': payload['sources'], 'prepared': prepared['prepared']})
        rows = {}
        for i, (cat, group) in enumerate(prepared['categories'].items()):
            source = group['largest']
            path = Path('/data/baseline') / cat / 'data' / source['id']
            if hash_file(path) != source['sha256']:
                raise ValueError('profile normal RGB changed')
            image = load_image(path)
            if i == 0:
                features(model, image[:256, :256])
                torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            output, grid, native, padded = features(model, image)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            finite = all(bool(torch.isfinite(f).all()) and float(f.float().std()) > 0 for f in output)
            peak = torch.cuda.max_memory_allocated() / 2**30
            rule = payload['contract']['gate']
            rows[cat] = {'id': source['id'], 'native': list(native), 'padded': list(padded), 'grid': list(grid),
                         'seconds': seconds, 'peak_vram_gib': peak, 'finite': finite,
                         'passed': finite and peak <= rule['maximum_vram_gib'] and seconds <= rule['maximum_forward_seconds']}
            print(f'{cat}: normal7B {native}, {seconds:.3f}s, {peak:.3f}GiB', flush=True)
            del image, output
            torch.cuda.empty_cache()
        result = {'status': 'completed', 'passed': all(r['passed'] for r in rows.values()), 'categories': rows,
                  'test_images_opened': 0, 'accuracy_evaluated': False}
        baseline.write_json(Path(directory) / 'profile.json', result)
        baseline.results.commit()
        return result
    return attempt(payload, directory, 'profile', 500, hourly, run)


@app.function(cpu=.125, memory=512, timeout=2400, volumes=baseline.mounts, max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    reserve_call(Path(directory) / 'ledger.jsonl', account=1, action='controller', hourly=rates['controller'], seconds=2400, cap=payload['contract']['budget_usd'])
    baseline.results.commit()
    status = {'status': 'running', 'phase': 'prepare'}
    try:
        baseline.write_json(Path(directory) / 'status.json', status)
        baseline.results.commit()
        prepare.remote(payload, directory, rates['cpu'])
        baseline.results.reload()
        status['phase'] = 'profile'
        baseline.write_json(Path(directory) / 'status.json', status)
        baseline.results.commit()
        result = profile.remote(payload, directory, rates['gpu'])
        baseline.results.reload()
        status.update(status='completed', passed=result['passed'])
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1000])
    baseline.write_json(Path(directory) / 'status.json', status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('use account1')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/round3-eight-preflight-v1.json').read_text())
    names = ['modal_round3_eight_preflight.py', 'modal_dinov3_7b_maps.py']
    payload = {'contract': cfg, 'manifests': {c: json.loads((baseline.REPO / 'artifacts/modal/baseline' / (c + '.json')).read_text()) for c in cfg['categories']},
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    gross = float(workspace.billing.summary().metered_cost)
    if gross + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('account main cap exceeded')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a100_80gb'))
    rates = {'cpu': 4 * cpu + 8 * mem, 'gpu': gpu + 4 * cpu + 64 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = rates['cpu'] * 930 / 3600 + rates['gpu'] * 530 / 3600 + rates['controller'] * 2430 / 3600
    if planned > cfg['budget_usd'] or (ROOT / 'launch.json').exists():
        raise ValueError('plan exceeds cap or existing launch requires inspection')
    directory = '/results/round3-eight-preflight/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'gross_before_usd': gross})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': cfg['budget_usd'], 'planned_usd': planned}))
