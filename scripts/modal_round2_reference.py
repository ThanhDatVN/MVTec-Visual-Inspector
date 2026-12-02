"""Pinned released-bank SuperADD inference; all preparation is done on CPU."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_pilot import cache as checkpoint_volume

ROOT = baseline.REPO / 'reports/studies/modal/round2'
SOURCES = baseline.REPO / 'artifacts/research/round2'
image = (baseline.image
         .add_local_dir(SOURCES / 'superadd', '/references/superadd', ignore=['**/__pycache__/**'])
         .add_local_dir(SOURCES / 'dinov3', '/references/dinov3', ignore=['**/__pycache__/**'])
         .add_local_dir(SOURCES / 'isvl', '/references/isvl', ignore=['**/__pycache__/**']))
app = modal.App('mvi-round2-released-reference', image=image)
ASSETS = Path('/cache/round2/released-reference')


def reference_imports():
    for path in ('/references/dinov3', '/references/superadd/utils',
                 '/references/superadd/tracks/industrial/src'):
        if path not in sys.path:
            sys.path.insert(0, path)


def native_model():
    import torch
    from safetensors.torch import load_file

    reference_imports()
    from dinov3.hub.backbones import dinov3_vith16plus

    with torch.device('meta'):
        model = dinov3_vith16plus(pretrained=False)
    model.load_state_dict(load_file(ASSETS / 'meta-inference.safetensors'), strict=True, assign=True)
    return model.eval()


@app.function(cpu=4, memory=16384, timeout=1200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def prepare(payload):
    return prepare_impl(payload)


def prepare_impl(payload):
    import urllib.request

    import torch
    from safetensors.torch import load_file, save_file

    from inspector.utils.hashing import hash_file

    reference_imports()
    from dinov3.hub.backbones import dinov3_vith16plus

    started = time.perf_counter()
    torch.set_num_threads(4)
    ASSETS.mkdir(parents=True, exist_ok=True)
    source = Path('/cache') / payload['checkpoint']['path']
    if hash_file(source) != payload['checkpoint']['sha256']:
        raise ValueError('M01 checkpoint pin changed')
    receipt_path = ASSETS / 'prepared.json'
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        valid = all(hash_file(ASSETS / name) == sha for name, sha in old['files'].items())
        required = {f'{cat}.{suffix}' for cat in payload['contract']['categories'] for suffix in ('npz', 'json')}
        if valid and required.issubset(old['files']):
            return {**old, 'reused': True, 'seconds': time.perf_counter() - started}
        if not valid:
            raise ValueError('released reference assets changed')
    converted = ASSETS / 'meta-inference.safetensors'
    if not converted.exists():
        state = load_file(source)
        translated = {}
        for key, value in state.items():
            target = key.replace('reg_token', 'storage_tokens').replace('.gamma_1', '.ls1.gamma').replace('.gamma_2', '.ls2.gamma')
            target = target.replace('.mlp.fc1_g.', '.mlp.w1.').replace('.mlp.fc1_x.', '.mlp.w2.').replace('.mlp.fc2.', '.mlp.w3.')
            if target.startswith('rope.'):
                continue
            translated[target] = value
        with torch.device('meta'):
            model = dinov3_vith16plus(pretrained=False)
        derived = []
        for key, target in model.state_dict().items():
            if key in translated:
                continue
            derived.append(key)
            if key.endswith('.bias_mask'):
                value = torch.ones(target.shape, dtype=target.dtype)
                value[len(value) // 3:2 * len(value) // 3] = 0
            elif key == 'rope_embed.periods':
                value = 100 ** (2 * torch.arange(target.numel(), dtype=torch.float32) / 32)
            elif key.endswith('.attn.qkv.bias') or key == 'mask_token':
                value = torch.zeros(target.shape, dtype=target.dtype)
            else:
                raise ValueError(f'unmapped active parameter: {key}')
            translated[key] = value
        model.load_state_dict(translated, strict=True, assign=True)
        save_file({k: v.contiguous() for k, v in translated.items()}, converted)
        baseline.write_json(ASSETS / 'conversion.json', {'source_sha256': payload['checkpoint']['sha256'],
                            'derived_keys': derived, 'strict_load': True, 'not_original_meta_file': True})
        del state, translated, model
    for cat in payload['contract']['categories']:
        for suffix in ('json', 'npz'):
            target = ASSETS / f'{cat}.{suffix}'
            if not target.exists():
                url = payload['contract']['bank_source'] + target.name
                temporary = target.with_suffix('.partial')
                request = urllib.request.Request(url, headers={'User-Agent': 'mvi-research'})
                with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as stream:
                    while block := response.read(8 * 2**20):
                        stream.write(block)
                temporary.replace(target)
                print(f'downloaded released {cat}.{suffix}: {target.stat().st_size} bytes', flush=True)
    files = {p.name: hash_file(p) for p in ASSETS.iterdir()
             if p != receipt_path and p.suffix in ('.npz', '.json', '.safetensors')}
    row = {'status': 'prepared', 'seconds': time.perf_counter() - started,
           'files': files, 'conversion': json.loads((ASSETS / 'conversion.json').read_text())}
    baseline.write_json(receipt_path, row)
    checkpoint_volume.commit()
    return row


@app.function(gpu='A10', cpu=4, memory=32768, timeout=300, volumes=baseline.mounts,
              env={'HF_HUB_OFFLINE': '1'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def parity(payload):
    return parity_impl(payload)


def parity_impl(payload):
    import numpy as np
    import timm
    import torch

    from inspector.data import load_category
    from inspector.data.transforms import load_image

    os.chdir('/workspace')
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    a = native_model().cuda()
    b = timm.create_model('vit_huge_plus_patch16_dinov3.lvd1689m', pretrained=True, dynamic_img_size=True).eval().cuda()
    idx = load_category('/data/baseline/fruit_jelly/data', 'fruit_jelly', layout='mvtec_ad2')
    rows = []
    with torch.inference_mode():
        for sample in list(idx['validation'])[:payload['contract']['feature_parity']['images']]:
            image_ = load_image(sample.image_path)[:640, :640]
            x = torch.from_numpy(image_.copy()).permute(2, 0, 1).float().cuda()[None] / 255
            x = (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor([.229, .224, .225])[None, :, None, None]
            fa = a.get_intermediate_layers(x, n=[7, 15, 23, 31], norm=False)
            fb = b.forward_intermediates(x, indices=[7, 15, 23, 31], norm=False, output_fmt='NCHW', intermediates_only=True)
            error = [float((u - v.flatten(2).transpose(1, 2)).square().mean().sqrt() / u.square().mean().sqrt()) for u, v in zip(fa, fb)]
            rows.append({'id': sample.rel_id(idx['validation'].root), 'relative_rms_by_layer': error})
    maximum = float(np.max([r['relative_rms_by_layer'] for r in rows]))
    return {'status': 'completed', 'seconds': time.perf_counter() - started, 'rows': rows,
            'maximum_relative_rms': maximum, 'gate': maximum <= payload['contract']['feature_parity']['maximum_relative_rms'],
            'precision': 'float32', 'device': torch.cuda.get_device_name()}


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def infer(cat, payload, directory):
    return infer_impl(cat, payload, directory)


def infer_impl(cat, payload, directory):
    import numpy as np
    import torch
    from modal_head_common import save_npz, verified
    from PIL import Image

    from inspector.data import load_category
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions
    from inspector.utils.hashing import hash_file

    reference_imports()
    import industrial.model as official

    class PinnedBackbone:
        def __init__(self, model_name, layers, device):
            if model_name != 'dinov3_vith16plus':
                raise ValueError('unexpected published backbone')
            self.dino = native_model().to(device)
            self.layers = layers
            self.model_patch_size = 16

        def __call__(self, x):
            with torch.inference_mode():
                return self.dino.get_intermediate_layers(x, n=self.layers, norm=False)

    os.chdir('/workspace')
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)  # noqa: NPY002 -- upstream preprocessing uses the legacy global RNG
    torch.backends.cuda.matmul.allow_tf32 = False
    prepared = json.loads((ASSETS / 'prepared.json').read_text())
    for name in ('meta-inference.safetensors', f'{cat}.json', f'{cat}.npz'):
        if hash_file(ASSETS / name) != prepared['files'][name]:
            raise ValueError('released reference checksum mismatch')
    official.DinoV3Backbone = PinnedBackbone  # loader only; inference/tiling/scoring/morphology stay upstream
    model = official.SuperADD.from_disk(ASSETS / cat)
    from modal_round2_common import frozen_baseline_paths

    base, _manifest, _identity, _old = frozen_baseline_paths(cat, payload['controls'][cat])
    idx = load_category(base / 'data', cat, layout='mvtec_ad2')
    output = Path(directory) / cat
    for split in ('validation', 'test_public'):
        samples = list(idx[split])
        raw_maps, masks, sizes, scores = [], [], [], []
        for n, sample in enumerate(samples):
            identity = sample.rel_id(idx[split].root)
            shard = output / 'image-checkpoints' / split / f'{fingerprint(identity)[:24]}.npz'
            key = fingerprint({'payload': payload, 'category': cat, 'id': identity,
                               'image_sha256': hash_file(sample.image_path),
                               'assets': {name: prepared['files'][name] for name in
                                          ('meta-inference.safetensors', f'{cat}.json', f'{cat}.npz')}})
            if payload.get('image_checkpoints') and verified(shard, key):
                with np.load(shard, allow_pickle=False) as z:
                    raw, binary, size, score_max = z['map'].copy(), z['mask'].copy(), tuple(z['size'].tolist()), float(z['score'])
            else:
                image_ = load_image(sample.image_path)
                x = torch.from_numpy(image_.copy()).permute(2, 0, 1).float() / 255
                score, binary = model.predict(x)
                raw, binary = score.astype(np.float16), binary.astype(np.uint8)
                size, score_max = (image_.shape[1], image_.shape[0]), float(score.max())
                if payload.get('image_checkpoints'):
                    save_npz(shard, {'map': raw, 'mask': binary, 'size': np.array(size), 'score': np.array(score_max)}, key)
            raw_maps.append(raw)
            masks.append(binary)
            sizes.append(size)
            scores.append(score_max)
            if n % 20 == 0:
                print(f'{cat}/{split}: {n + 1}/{len(samples)}', flush=True)
        prediction = SplitPredictions(split=split, ids=[s.rel_id(idx[split].root) for s in samples],
            labels=np.array([s.label for s in samples]), defect_types=[s.defect_type for s in samples],
            scores=np.array(scores), raw_maps=raw_maps, input_sizes=sizes, native_sizes=sizes,
            mask_paths=[str(s.mask_path) if s.mask_path else None for s in samples])
        prediction.save(output, relative_to=base / 'data')
        folder = output / split
        folder.mkdir(parents=True, exist_ok=True)
        for i, mask in enumerate(masks):
            Image.fromarray(mask).save(folder / f'{i:04d}.png')
        baseline.results.commit()
    row = {'status': 'completed', 'category': cat, 'seconds': time.perf_counter() - started,
           'threshold': model.threshold, 'config': json.loads((ASSETS / f'{cat}.json').read_text()),
           'files': {p.relative_to(output).as_posix(): hash_file(p) for p in output.rglob('*') if p.is_file()},
           'device': torch.cuda.get_device_name(), 'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20}
    baseline.write_json(output / 'inference.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def evaluate_reference(cat, directory):
    return evaluate_reference_impl(cat, directory)


def evaluate_reference_impl(cat, directory):
    import cv2
    import numpy as np
    from PIL import Image

    from inspector.evaluate import EvalConfig, SplitPredictions, evaluate
    from inspector.metrics.aupro import PROAccumulator
    from inspector.utils.hashing import hash_file

    started = time.perf_counter()
    cv2.setNumThreads(4)
    root = Path(directory) / cat
    receipt = json.loads((root / 'inference.json').read_text())
    if not all(hash_file(root / name) == sha for name, sha in receipt['files'].items()):
        raise ValueError('reference maps or masks changed before evaluation')
    data_root = Path('/data/baseline') / cat / 'data'
    val, test = [SplitPredictions.load(root, s, root=data_root) for s in ('validation', 'test_public')]
    rate = min(1., 2_000_000 / sum(w * h for w, h in test.native_sizes))
    counts = {s: np.zeros(7, dtype=np.int64) for s in ('all', 'regular', 'shift')}
    pro = {s: PROAccumulator(negative_rate=rate, seed=0) for s in counts}
    for i, (native, truth) in enumerate(zip(test.native_maps(0.), test.masks())):
        with Image.open(root / 'test_public' / f'{i:04d}.png') as im:
            mask = cv2.resize(np.array(im), native.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        reject, label = bool(mask.any()), bool(test.labels[i])
        px = (np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth))
        im = (reject and label, reject and not label, not reject and label, not reject and not label)
        for subset in ('all', 'regular' if test.ids[i].endswith('_regular.png') else 'shift'):
            counts[subset] += (*px, *im)
            pro[subset].add(native.astype(np.float16).astype(np.float32), truth)
    rows = {}
    for subset, count in counts.items():
        tp, fp, fn, itp, ifp, ifn, itn = (int(v) for v in count)
        rows[subset] = {'segf1': 2 * tp / max(1, 2 * tp + fp + fn),
            'classf1': 2 * itp / max(1, 2 * itp + ifp + ifn),
            'normal_image_fpr': ifp / max(1, ifp + itn),
            'pixel_counts': [tp, fp, fn], 'image_counts': [itp, ifp, ifn, itn],
            'aupro_005': pro[subset].curves((.05,), num_thresholds=512)[.05].au_pro}
    row = {'status': 'completed', 'category': cat, 'rows': rows,
           'calibrated_image_score_metrics': evaluate(val, test, EvalConfig(smoothing_sigma=0., report_oracle=False)),
           'seconds': time.perf_counter() - started, 'promotion': False}
    baseline.write_json(root / 'evaluation.json', row)
    baseline.results.commit()
    return row


@app.function(cpu=.125, memory=256, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / 'ledger.jsonl'
    status = {'status': 'running', 'phase': 'prepare', 'production_promotion': False}

    def persist():
        baseline.write_json(output / 'status.json', status)
        baseline.results.commit()

    def run(name, function, args, seconds, hourly):
        status['phase'] = name
        saved = output / f'{name}.json'
        if saved.exists():
            return json.loads(saved.read_text())
        baseline.reserve(ledger, category='reference', action=name, hourly=hourly,
                         seconds=seconds, cap=payload['contract']['budget']['total_usd'])
        persist()
        result = function.remote(*args)
        baseline.write_json(saved, result)
        persist()
        return result

    try:
        baseline.reserve(ledger, category='controller', action='reference-controller', hourly=rates['controller'],
                         seconds=7200, cap=payload['contract']['budget']['total_usd'])
        persist()
        run('prepare', prepare, (payload,), 1200, rates['cpu'])
        got = run('parity', parity, (payload,), 300, rates['gpu'])
        if not got['gate']:
            raise ValueError('Meta/timm validation feature parity failed; no test inference launched')
        for cat in payload['contract']['categories']:
            run(cat + '-infer', infer, (cat, payload, directory), 1800, rates['gpu'])
            run(cat + '-evaluate', evaluate_reference, (cat, directory), 600, rates['cpu'])
        status.update(status='completed', phase='reference_results')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1600])
    persist()
    return status


@app.local_entrypoint()
def main(protocol_file: str = 'released-superadd-v1.json'):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '1':
        raise ValueError('R1 uses account 1 cached public data and pinned checkpoint')
    if protocol_file not in ('released-superadd-v1.json', 'released-superadd-mask-screen-v1.json'):
        raise ValueError('only frozen released-bank protocols are allowed')
    screen = 'mask-screen' in protocol_file
    contract = json.loads((baseline.REPO / 'configs/experiments/modal' / protocol_file).read_text())
    if screen:
        ledger = baseline.REPO / 'artifacts/modal/round2-reference-ledger.jsonl'
        prior = sum(json.loads(line)['reserved_usd'] for line in ledger.read_text().splitlines())
        if prior + contract['budget']['total_usd'] > contract['budget']['reference_family_usd']:
            raise ValueError('reference family budget would be exceeded')
    receipts = json.loads((SOURCES / 'source-receipts.json').read_text())
    if any(receipts[k] != value for k, value in contract['sources'].items()):
        raise ValueError('upstream source pin changed')
    weights = json.loads((baseline.REPO / 'reports/studies/modal/preparation.json').read_text())['checkpoint_sha256']
    relative = next(k for k in weights if k.endswith('model.safetensors'))
    payload = {'contract': contract, 'checkpoint': {'path': relative, 'sha256': weights[relative]},
               'controls': {cat: json.loads((baseline.OUT / f'{cat}-evaluate.json').read_text())['identity']
                            for cat in contract['categories']}}
    w = modal.Workspace.from_context()
    if float(w.billing.summary().metered_cost) + contract['budget']['total_usd'] > 25:
        raise ValueError('account main budget would be exceeded')
    live = w.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .25 * mem}
    directory = '/results/round2-reference/' + fingerprint(payload)[:20]
    call = pipeline.spawn(payload, directory, rates)
    launch_path = ROOT / ('reference-screen-launch.json' if screen else 'reference-launch.json')
    baseline.write_json(launch_path, {'remote_directory': directory.removeprefix('/results'),
                        'function_call_id': call.object_id, 'payload': payload, 'rates': rates})
    print(json.dumps({'directory': directory, 'call_id': call.object_id, 'cap_usd': contract['budget']['total_usd']}))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--screen', action='store_true')
    screen = parser.parse_args().screen
    launch = json.loads((ROOT / ('reference-screen-launch.json' if screen else 'reference-launch.json')).read_text())
    directory = launch['remote_directory']
    names = ['status', 'prepare', 'parity']
    for cat in launch['payload']['contract']['categories']:
        names.extend((cat + '-infer', cat + '-evaluate'))
    for name in names:
        try:
            raw = b''.join(baseline.results.read_file(directory + '/' + name + '.json'))
        except FileNotFoundError:
            continue
        baseline.write_json(ROOT / ('reference-screen' if screen else 'reference') / f'{name}.json', json.loads(raw))
    try:
        raw = b''.join(baseline.results.read_file(directory + '/ledger.jsonl'))
        ledger_name = 'round2-reference-screen-ledger.jsonl' if screen else 'round2-reference-ledger.jsonl'
        (baseline.REPO / 'artifacts/modal' / ledger_name).write_bytes(raw)
    except FileNotFoundError:
        pass
    print((ROOT / ('reference-screen' if screen else 'reference') / 'status.json').read_text())
