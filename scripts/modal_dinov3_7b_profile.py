"""Pinned public 7B weight preparation followed by bounded native normal profiling."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import reserve_call
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-dinov3-7b-normal-profile', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/dinov3-7b-normal-profile'


@app.function(cpu=4, memory=8192, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare(payload, directory, hourly):
    def run():
        from huggingface_hub import hf_hub_download
        from modal_pilot import cache

        from inspector.utils.hashing import hash_file

        cfg = payload['contract']
        if hash_file('/workspace/scripts/modal_dinov3_7b_profile.py') != payload['worker_sha256']:
            raise ValueError('profile implementation changed')
        cache.reload()
        path = Path(hf_hub_download(cfg['checkpoint_repository'], 'model.safetensors',
                                   revision=cfg['checkpoint_revision'], cache_dir='/cache/hf/hub', token=False))
        if path.stat().st_size != cfg['checkpoint_bytes'] or hash_file(path) != cfg['checkpoint_sha256']:
            raise ValueError('public checkpoint failed pinned size/SHA check')
        cache.commit()
        canonical = Path('/cache') / path.resolve().relative_to(Path('/cache').resolve())
        result = {'status': 'prepared', 'checkpoint': str(canonical), 'resolved_blob_name': path.resolve().name,
                  'bytes': path.stat().st_size, 'sha256': cfg['checkpoint_sha256'], 'test_images_opened': 0, 'gpu_calls': 0}
        baseline.write_json(Path(directory) / 'prepare.json', result)
        baseline.results.commit()
        print('7B public checkpoint size and SHA verified on CPU', flush=True)
        return result
    return attempt(payload, directory, 'prepare', 900, hourly, run)


@app.function(gpu='A100-80GB', cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def profile(payload, directory, hourly):
    def run():
        import numpy as np
        import timm
        import torch
        from safetensors.torch import load_file

        from inspector.data.transforms import ImageTransform, load_image
        from inspector.utils.hashing import hash_file
        from inspector.utils.seed import seed_everything

        cfg = payload['contract']
        if hash_file('/workspace/scripts/modal_dinov3_7b_profile.py') != payload['worker_sha256']:
            raise ValueError('profile implementation changed')
        baseline.data.reload()
        prepared = json.loads((Path(directory) / 'prepare.json').read_text())
        path = Path(prepared['checkpoint'])
        if prepared['sha256'] != cfg['checkpoint_sha256'] or path.stat().st_size != cfg['checkpoint_bytes'] or path.resolve().name != prepared['resolved_blob_name']:
            raise ValueError('CPU-verified checkpoint provenance changed')
        seed_everything(0)
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        started = time.perf_counter()
        model = timm.create_model('vit_7b_patch16_dinov3', pretrained=False, num_classes=0,
                                  dynamic_img_size=True, device='cuda', dtype=torch.bfloat16)
        state = load_file(str(path), device='cpu')
        model.load_state_dict(state, strict=True)
        del state
        model.eval().to(device='cuda', dtype=torch.bfloat16)
        model.rope.periods = model.rope.periods.to(torch.bfloat16).to(torch.float32)
        loading_seconds = time.perf_counter() - started
        indices = [len(model.blocks) - 2, len(model.blocks) - 1]
        transform = ImageTransform(mode='none', long_side=None)
        rows = []
        for i, source in enumerate(payload['normals']):
            image_path = Path('/data/native-cnn') / source['category'] / 'data' / source['id']
            if source['label'] != 0 or source['split'] not in ('train', 'validation') or hash_file(image_path) != source['sha256']:
                raise ValueError('profile source is not a registered normal')
            image = load_image(image_path)
            h, w = image.shape[:2]
            if i == 0:
                warmup = torch.as_tensor(transform.normalize_image(image[:256, :256])[None], device='cuda', dtype=torch.bfloat16)
                with torch.inference_mode():
                    model.forward_intermediates(warmup, indices=indices, norm=True, output_fmt='NCHW', intermediates_only=True)
                torch.cuda.synchronize()
                del warmup
            padded = np.pad(image, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode='edge')
            ph, pw = padded.shape[:2]
            tensor = torch.as_tensor(transform.normalize_image(padded)[None], device='cuda', dtype=torch.bfloat16)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                features = model.forward_intermediates(tensor, indices=indices, norm=True, output_fmt='NCHW', intermediates_only=True)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            finite = all(bool(torch.isfinite(f).all()) and float(f.float().std()) > 0 for f in features)
            shapes = [list(f.shape) for f in features]
            peak = torch.cuda.max_memory_allocated() / 2**30
            passed = shapes == [[1, 4096, ph // 16, pw // 16]] * 2 and finite and peak <= cfg['gates']['maximum_allocated_vram_gib'] and seconds <= cfg['gates']['maximum_full_frame_seconds']
            rows.append({'category': source['category'], 'id': source['id'], 'native': [w, h], 'padded': [pw, ph],
                         'feature_shapes': shapes, 'finite_nonconstant': finite, 'full_frame_seconds': seconds,
                         'peak_allocated_vram_gib': peak, 'passed': passed})
            print(f'{source["category"]}: 7B native {seconds:.3f}s, peak {peak:.3f} GiB, passed={passed}', flush=True)
            del image, padded, tensor, features
            torch.cuda.empty_cache()
        result = {'status': 'completed', 'passed': all(r['passed'] for r in rows), 'rows': rows,
                  'device': torch.cuda.get_device_name(), 'weight_loading_seconds': loading_seconds,
                  'block_indices_zero_based': indices, 'model_parameters': sum(p.numel() for p in model.parameters()),
                  'torch_version': str(torch.__version__), 'timm_version': timm.__version__,
                  'checkpoint_sha256': prepared['sha256'], 'test_images_opened': 0, 'optimizer_steps': 0, 'accuracy_evaluated': False}
        baseline.write_json(Path(directory) / 'profile.json', result)
        baseline.results.commit()
        return {'status': 'completed', 'passed': result['passed']}
    return attempt(payload, directory, 'profile', 600, hourly, run)


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    folder = Path(directory)
    status = {'status': 'running', 'phase': 'prepare'}
    calls = {}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.write_json(folder / 'calls.json', calls)
        baseline.results.commit()
    try:
        reserve_call(folder / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'], seconds=3600, cap=payload['contract']['budget_usd'])
        persist()
        for name, function, rate in (('prepare', prepare, rates['cpu']), ('profile', profile, rates['gpu'])):
            invocation = function.spawn(payload, directory, rate)
            calls[name], status['phase'] = invocation.object_id, name
            persist()
            answer = invocation.get()
            baseline.results.reload()
        status.update(status='completed', phase='normal_feasibility_result', passed=answer['passed'])
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1000])
    persist()
    return status


@app.local_entrypoint()
def main(execution_revision: str = ''):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/dinov3-7b-normal-profile-v1.json').read_text())
    prior = baseline.REPO / 'reports/studies/modal/native-cnn-pilot'
    native = json.loads((prior / 'launch.json').read_text())['payload']
    normals = []
    for cat in cfg['categories']:
        identity = json.loads((prior / (cat + '-inference.json')).read_text())['banks']['native']['profile_image']
        row = next(r for r in native['manifests'][cat]['entries'] if r['id'] == identity)
        normals.append({'category': cat, **row})
    payload = {'contract': cfg, 'normals': normals, 'worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    if cfg['prior_account_caps_usd'] + cfg['budget_usd'] > cfg['account_allocation_usd'] or float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('account budget exceeded')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a100_80gb'))
    rates = {'cpu': 4 * cpu + 8 * mem, 'gpu': gpu + 4 * cpu + 64 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = rates['cpu'] * 930 / 3600 + rates['gpu'] * 630 / 3600 + rates['controller'] * 3630 / 3600
    old, prior_budget = None, {}
    if (ROOT / 'launch.json').exists():
        old = json.loads((ROOT / 'launch.json').read_text())
        fix = json.loads((baseline.REPO / 'configs/experiments/modal/dinov3-7b-profile-execution-fix-v1.json').read_text())
        if execution_revision != fix['revision'] or old['payload']['worker_sha256'] != fix['old_worker_sha256'] or payload['worker_sha256'] != fix['new_worker_sha256']:
            raise ValueError('explicit registered constructor-only revision required')
        if old['payload']['contract'] != cfg or old['payload']['normals'] != normals or modal.FunctionCall.from_id(old['call_id']).get(timeout=0)['status'] != 'failed':
            raise ValueError('recovery must preserve contract and normals and follow a failed root')
        prior_budget = json.loads((ROOT / 'query-failure-budget-ledger.json').read_text())
    if planned + prior_budget.get('held_reservations_usd', 0) > cfg['budget_usd']:
        raise ValueError('failed reservations plus new planned slots exceed cap')
    if old:
        baseline.write_json(ROOT / 'launch-history' / (old['call_id'] + '.json'), old)
    directory = '/results/dinov3-7b-normal-profile/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_reservations_usd': planned,
                         'execution_revision': execution_revision, 'prior_budget': prior_budget})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': cfg['budget_usd'], 'planned_usd': planned}))
