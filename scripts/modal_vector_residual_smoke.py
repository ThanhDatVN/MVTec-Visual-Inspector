"""Account-3 normal-only CUDA feasibility; no optimizer steps or test features."""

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
from modal_pilot import cache
from modal_round2_common import reserve_call, retry_failed_controller

app = modal.App('mvi-vector-residual-normal-smoke', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/vector-residual-smoke'
LAUNCH = ROOT / 'launch.json'


def attempt(payload, directory, stage, seconds, hourly, function):
    baseline.results.reload()
    action = stage + '-' + uuid.uuid4().hex[:12]
    reserve_call(Path(directory) / 'ledger.jsonl', account=3, action=action, hourly=hourly,
                 seconds=seconds, cap=payload['contract']['budget_usd'])
    baseline.results.commit()
    started = time.perf_counter()
    try:
        row = function()
        state, error = 'completed', None
    except Exception as exc:
        row, state, error = None, 'failed', f'{type(exc).__name__}: {str(exc)[:1200]}'
    baseline.write_json(Path(directory) / 'attempts' / f'{action}.json',
                        {'stage': stage, 'status': state, 'seconds': time.perf_counter() - started,
                         'hourly_usd': hourly, 'error': error})
    baseline.results.commit()
    if error:
        raise RuntimeError(error)
    return row


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare(payload, directory, rates):
    def run():
        import urllib.request

        from huggingface_hub import hf_hub_download

        from inspector.utils.hashing import hash_file

        baseline.data.reload()
        cache.reload()
        for sources in payload['sources'].values():
            for row in sources.values():
                if hash_file(Path('/data/vector-residual-smoke/raw') / row['id']) != row['sha256']:
                    raise ValueError('normal source checksum changed')
        repo = payload['hf']['repository']
        for filename in ('config.json', 'model.safetensors'):
            hf_hub_download(repo, filename=filename, revision=payload['hf']['revision'], cache_dir='/cache/hf/hub')
        weight = Path('/cache') / payload['hf']['cache_path']
        if hash_file(weight) != payload['hf']['sha256']:
            raise ValueError('H+ checkpoint differs from M01')
        ref = Path('/cache/hf/hub/models--' + repo.replace('/', '--') + '/refs/main')
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(payload['hf']['revision'])
        wrn = Path('/cache/torch/hub/checkpoints') / payload['wrn']['filename']
        if not wrn.exists():
            temporary = wrn.with_suffix('.partial')
            temporary.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(payload['wrn']['url'], timeout=90) as source, temporary.open('wb') as dest:
                while block := source.read(8 << 20):
                    dest.write(block)
            temporary.replace(wrn)
        if hash_file(wrn) != payload['wrn']['sha256']:
            raise ValueError('WRN checkpoint differs from M01')
        cache.commit()
        row = {'status': 'prepared', 'normal_images': 6, 'test_images_opened': 0,
               'checkpoint_sha256': {'dino': payload['hf']['sha256'], 'wrn': payload['wrn']['sha256']}}
        baseline.write_json(Path(directory) / 'prepare.json', row)
        baseline.results.commit()
        return row
    return attempt(payload, directory, 'prepare', 900, rates['cpu'], run)


def compute(payload, directory):
    import gc

    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchvision
    from modal_vector_residual_model import crop_window, decoder, indexed_nn, windows

    from inspector.data.transforms import ImageTransform, load_image
    from inspector.models.tiled_knn import TiledKNN
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    if hash_file('/workspace/scripts/modal_vector_residual_model.py') != payload['model_source_sha256']:
        raise ValueError('registered residual model implementation changed')
    cfg, gates = payload['contract'], payload['contract']['gates']
    seed_everything(cfg['seed'])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    baseline.data.reload()
    cache.reload()
    if hash_file(Path('/cache') / payload['hf']['cache_path']) != payload['hf']['sha256']:
        raise ValueError('DINO weight changed after CPU preparation')
    dino = TiledKNN(backbone='vit_huge_plus_patch16_dinov3', weights='lvd1689m', layers=(7, 15, 23, 31),
                    scale=.625, tile=640, overlap=128, compute='bf16', device='cuda', query_chunk=256, bank_chunk=512)
    wrn = torchvision.models.wide_resnet50_2(weights='IMAGENET1K_V1').eval().cuda()
    for parameter in wrn.parameters():
        parameter.requires_grad_(False)
    captured = {}
    hooks = [getattr(wrn, name).register_forward_hook(lambda _m, _i, out, name=name: captured.__setitem__(name, out))
             for name in ('layer1', 'layer2')]
    transform = ImageTransform(mode='none', long_side=None)
    rows = {}
    for cat, sources in payload['sources'].items():
        torch.cuda.reset_peak_memory_stats()
        images, grids, coverage = {}, {}, {}
        for role, source in sources.items():
            path = Path('/data/vector-residual-smoke/raw') / source['id']
            if hash_file(path) != source['sha256'] or '/train/good/' not in source['id']:
                raise ValueError('smoke received non-normal or changed source')
            image = load_image(path)
            h, w = image.shape[:2]
            plan = windows(h, w, cfg['tile_native'], cfg['overlap_native'])
            covered = np.zeros((h, w), dtype=np.uint8)
            for y, x in plan:
                covered[y[2]:y[3], x[2]:x[3]] += 1
            if not np.all(covered == 1):
                raise ValueError('tile ownership does not cover every native pixel once')
            coverage[role] = {'native_size_hw': [h, w], 'windows': len(plan), 'coverage_once': True}
            images[role] = transform.normalize_image(crop_window(image, plan[0], cfg['tile_native']))
            grids[role] = dino._grid(images[role])
            del image, covered
        if sources['bank']['id'] == sources['head_train']['id']:
            raise ValueError('head query entered its own bank')
        dino.banks, dino.means, dino.bank_norms = [], [], []
        scalar, vector, parity = [], [], []
        with torch.no_grad():
            for li, (reference, query) in enumerate(zip(grids['bank'], grids['head_train'])):
                if tuple(query.shape) != (1280, 40, 40):
                    raise ValueError('DINO features do not match registered geometry')
                bank = reference.reshape(1280, -1).T.contiguous()
                mean = bank.float().mean(0).half()
                bank = bank - mean
                norms = bank.float().square().sum(1)
                q = query.reshape(1280, -1).T.contiguous()
                dino.banks.append(bank)
                dino.means.append(mean)
                dino.bank_norms.append(norms)
                old = dino._nn_distance(li, q)
                distance, index, centered = indexed_nn(q, bank, mean, norms)
                rms = float(torch.sqrt(torch.mean((distance - old).square())) / torch.sqrt(torch.mean(old.square())).clamp_min(1e-12))
                if rms > gates['nearest_distance_relative_rms_max']:
                    raise ValueError('indexed NN does not replay frozen distance arithmetic')
                residual = (centered.float() - bank[index].float()).abs()
                cosine = 1 - F.cosine_similarity(q.float(), bank[index].float() + mean.float(), dim=1)
                scalar.append(torch.stack([distance / 1280, cosine], 1).T.reshape(1, 2, 40, 40).clone())
                vector.append(torch.cat([residual, cosine[:, None]], 1).T.reshape(1, 1281, 40, 40).clone())
                parity.append({'block': (7, 15, 23, 31)[li], 'relative_rms': rms, 'bank_rows': len(bank),
                               'all_indices_valid': bool(torch.all((index >= 0) & (index < len(bank))))})
            rgb = torch.as_tensor(images['head_train'][None], device='cuda')
            with torch.inference_mode():
                wrn(rgb)
            skip1, skip2 = (captured[name].clone() for name in ('layer1', 'layer2'))
        torch.manual_seed(cfg['seed'])
        control, candidate = decoder(2).cuda(), decoder(1281).cuda()
        shared = {k: v for k, v in control.state_dict().items() if not k.startswith('projections.')}
        candidate.load_state_dict(shared, strict=False)
        models = {}
        for name, net, inputs in (('scalar', control, scalar), ('vector', candidate, vector)):
            parameters = sum(p.numel() for p in net.parameters())
            if parameters > gates['parameters_per_head_max']:
                raise ValueError('mask decoder exceeds parameter cap')
            output = net(inputs, skip1, skip2, rgb)
            if list(output.shape[-2:]) != gates['output_size'] or not torch.isfinite(output).all():
                raise ValueError('mask decoder geometry or forward finiteness gate failed')
            output.square().mean().backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                raise ValueError('nonfinite mask-head backward')
            models[name] = {'parameters': parameters, 'output_shape': list(output.shape), 'finite_backward': True, 'optimizer_steps': 0}
            net.zero_grad(set_to_none=True)
            del output
        peak = torch.cuda.max_memory_allocated() / 2**30
        if peak > gates['peak_vram_gib_max']:
            raise ValueError('normal-only VRAM gate failed')
        row = {'category': cat, 'coverage': coverage, 'nn_parity': parity, 'models': models,
               'peak_vram_gib': peak, 'original_roles_disjoint': True, 'test_images_opened': 0, 'optimizer_steps': 0}
        rows[cat] = row
        baseline.write_json(Path(directory) / f'{cat}-smoke.json', row)
        baseline.results.commit()
        print(f'{cat}: normal-only vector/NN/decoder gates passed, peak {peak:.3f} GiB', flush=True)
        captured.clear()
        dino.banks, dino.means, dino.bank_norms = [], [], []
        del control, candidate, scalar, vector, grids, rgb, skip1, skip2, net, inputs, shared
        gc.collect()
        torch.cuda.empty_cache()
    for hook in hooks:
        hook.remove()
    return {'status': 'completed', 'categories': rows, 'test_images_opened': 0, 'optimizer_steps': 0,
            'accuracy_evidence': False, 'device': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
            'torchvision': str(torchvision.__version__), 'model_source_sha256': hash_file('/workspace/scripts/modal_vector_residual_model.py')}


@app.function(gpu='A10', cpu=4, memory=32768, timeout=600, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def smoke(payload, directory, rates):
    row = attempt(payload, directory, 'gpu-smoke', 600, rates['gpu'], lambda: compute(payload, directory))
    baseline.write_json(Path(directory) / 'smoke.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts,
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
    status = {'status': 'running', 'phase': 'prepare', 'accuracy_evidence': False}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.results.commit()

    try:
        reserve_call(folder / 'ledger.jsonl', account=3, action='controller-' + uuid.uuid4().hex[:12],
                     hourly=rates['controller'], seconds=3600, cap=payload['contract']['budget_usd'])
        persist()
        for stage, function in (('prepare', prepare), ('smoke', smoke)):
            if (folder / f'{stage}.json').exists():
                continue
            status['phase'] = stage
            persist()
            if stage not in calls:
                call = function.spawn(payload, directory, rates)
                calls[stage] = call.object_id
                baseline.write_json(calls_path, calls)
                baseline.results.commit()
            modal.FunctionCall.from_id(calls[stage]).get()
            baseline.results.reload()
        status.update(status='completed', phase='normal_geometry_and_decoder_gates')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(resume: bool = False):
    from modal_vector_residual_model import roles

    def hash_file(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            while block := stream.read(8 << 20):
                digest.update(block)
        return digest.hexdigest()

    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('normal vector smoke uses workspace 3')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/vector-residual-normal-smoke-v1.json').read_text())
    if cfg['prior_native_stage_cap_usd'] + cfg['parent_vector_stage_cap_usd'] > cfg['account_round2_allocation_usd']:
        raise ValueError('parent account envelope exceeded')
    weight = json.loads((baseline.REPO / 'reports/studies/modal/preparation.json').read_text())['checkpoint_sha256']
    hf_path = next(k for k in weight if k.endswith('model.safetensors'))
    snapshot = hf_path.split('/snapshots/')[1].split('/')[0]
    payload = {'contract': cfg, 'sources': {}, 'partitions': {},
               'hf': {'repository': 'timm/vit_huge_plus_patch16_dinov3.lvd1689m', 'revision': snapshot,
                      'cache_path': hf_path, 'sha256': weight[hf_path]},
               'wrn': {'filename': 'wide_resnet50_2-95faca4d.pth',
                       'url': 'https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth',
                       'sha256': weight['torch/hub/checkpoints/wide_resnet50_2-95faca4d.pth']},
               'model_source_sha256': hash_file(baseline.REPO / 'scripts/modal_vector_residual_model.py')}
    for cat in cfg['categories']:
        manifest = json.loads((baseline.REPO / 'artifacts/modal/baseline' / f'{cat}.json').read_text())
        entries = {r['id']: r for r in manifest['entries'] if r['split'] == 'train' and r['label'] == 0}
        groups = roles(list(entries), cat, cfg['seed'])
        payload['partitions'][cat] = groups
        payload['sources'][cat] = {role: entries[groups[role][0]] for role in ('bank', 'head_train')}
    workspace = modal.Workspace.from_context()
    if float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('account main cap would be exceeded')
    with baseline.data.batch_upload(force=True) as upload:
        for sources in payload['sources'].values():
            for row in sources.values():
                path = baseline.REPO / 'data/raw/mvtec_ad2' / row['id']
                if hash_file(path) != row['sha256']:
                    raise ValueError('local normal image differs from M02 manifest')
                upload.put_file(path, '/vector-residual-smoke/raw/' + row['id'])
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = rates['cpu'] * 930 / 3600 + rates['gpu'] * 630 / 3600 + rates['controller'] * 3630 / 3600
    if planned > cfg['budget_usd']:
        raise ValueError('live-rate smoke reservations exceed cap')
    directory = '/results/vector-residual-smoke/' + fingerprint(payload)[:20]
    if resume:
        old = json.loads(LAUNCH.read_text())
        if old['payload']['contract'] != cfg or old['payload']['sources'] != payload['sources']:
            raise ValueError('resume cannot change normal inputs or protocol')
        baseline.write_json(ROOT / 'launch-history' / (old['function_call_id'] + '.json'), old)
        payload, directory = old['payload'], '/results' + old['remote_directory']
    call = pipeline.spawn(payload, directory, rates, resume=resume)
    baseline.write_json(LAUNCH, {'remote_directory': directory.removeprefix('/results'), 'function_call_id': call.object_id,
                               'payload': payload, 'rates': rates,
                               'execution_worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(json.dumps({'call_id': call.object_id, 'cap_usd': cfg['budget_usd'], 'parent_cap_usd': 8, 'planned_reservations_usd': planned}))


if __name__ == '__main__':
    launch = json.loads(LAUNCH.read_text())
    directory = launch['remote_directory']
    paths = ['status.json', 'prepare.json', 'smoke.json', 'ledger.jsonl']
    paths.extend(c + '-smoke.json' for c in launch['payload']['contract']['categories'])
    try:
        paths.extend('attempts/' + Path(e.path).name for e in baseline.results.listdir(directory + '/attempts'))
    except FileNotFoundError:
        paths = list(paths)
    for name in paths:
        try:
            raw = b''.join(baseline.results.read_file(directory + '/' + name))
        except FileNotFoundError:
            continue
        target = baseline.REPO / 'artifacts/modal/vector-residual-smoke/ledger.jsonl' if name.endswith('.jsonl') else ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print((ROOT / 'status.json').read_text())
