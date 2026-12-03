"""R3 numerical fork: explicit data root and normal/public stage separation only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import normal_selection


def lattice_indices(grid, shape=(16, 64)):
    h, w = grid
    rows, cols = shape
    if h < rows or w < cols:
        raise ValueError('feature grid is too small for the registered lattice')
    ys = np.floor((np.arange(rows) + .5) * h / rows).astype(np.int64)
    xs = np.floor((np.arange(cols) + .5) * w / cols).astype(np.int64)
    return (ys[:, None] * w + xs[None]).ravel()


def run(cat, payload, directory, requested_split):
    import cv2
    import torch
    from PIL import Image

    from inspector.data import load_category
    from inspector.data.transforms import ImageTransform, load_image
    from inspector.evaluate import SplitPredictions
    from inspector.models.patchcore import PatchCore, greedy_coreset, random_projection
    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    cfg = payload['contract']
    root = Path(payload['data_root']) / cat / 'data'
    index = load_category(root, cat, layout='mvtec_ad2')
    if index['train'].n_anomalous or index['validation'].n_anomalous:
        raise ValueError('bank fitting received anomalous training data')
    samples = list(index['train'])
    mapping = {s.rel_id(index['train'].root): s for s in samples}
    selected = normal_selection(list(mapping), cat, cfg['seed'], cfg['normal_images'])
    checkpoint = Path('/cache/torch/hub/checkpoints') / payload['checkpoint']['filename']
    if hash_file(checkpoint) != payload['checkpoint']['sha256']:
        raise ValueError('frozen WRN checkpoint changed')
    seed_everything(cfg['seed'])
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(directory) / cat
    output.mkdir(parents=True, exist_ok=True)
    normal = [mapping[i] for i in selected] + list(index['validation'])

    def area(sample):
        with Image.open(sample.image_path) as im:
            return im.width * im.height

    largest = max(normal, key=area)
    models, records = {}, {}
    for mode in cfg['variants']:
        transform = ImageTransform(mode='none', long_side=None) if mode == 'native' else ImageTransform(long_side=1280)
        model = PatchCore(transform=transform, backbone='wide_resnet50_2', weights='IMAGENET1K_V1',
                          layers=('layer2',), projection_dim=512, bank_ratio=None, bank_size=10000,
                          patch_pool=3, reweight=False, query_chunk=1024, batch_size=1, feature_dtype='float16',
                          device='cuda', seed=cfg['seed'])
        key = fingerprint({'category': cat, 'variant': mode, 'contract': cfg, 'selected_ids': selected,
                           'train_manifest': payload['manifests'][cat]['content_manifests']['train'],
                           'weights': payload['checkpoint']['sha256'], 'model_source': payload['model_source_sha256']})
        torch.cuda.reset_peak_memory_stats()
        image = load_image(largest.image_path)
        normalized = transform.normalize_image(transform.resize_image(image))
        probe, grid = model.extractor.embed_batch(normalized[None])
        peak = torch.cuda.max_memory_allocated() / 2**30
        if peak > cfg['normal_geometry_gate']['maximum_allocated_vram_gib']:
            raise ValueError('normal-only full-frame VRAM feasibility gate failed; native resolution unchanged')
        lattice_indices(grid, cfg['bank']['normalized_lattice'])
        del image, normalized, probe
        torch.cuda.empty_cache()
        bank_path = output / mode / 'bank.npz'
        if verified(bank_path, key):
            with np.load(bank_path, allow_pickle=False) as z:
                bank = z['bank'].copy()
            reused = True
        else:
            candidates = []
            for i, identity in enumerate(selected):
                shard = output / mode / 'normal-candidates' / f'{fingerprint(identity)[:24]}.npz'
                shard_key = fingerprint({'bank_key': key, 'id': identity})
                if verified(shard, shard_key):
                    with np.load(shard, allow_pickle=False) as z:
                        features = z['features'].copy()
                else:
                    image = load_image(mapping[identity].image_path)
                    values, grid = model.extractor.embed_batch(transform.normalize_image(transform.resize_image(image))[None])
                    positions = lattice_indices(grid, cfg['bank']['normalized_lattice'])
                    features = values[0, torch.as_tensor(positions, device=values.device)].cpu().numpy().copy()
                    save_npz(shard, {'features': features}, shard_key)
                    del values, image
                candidates.append(features)
                if i % 8 == 0:
                    print(f'{cat}/{mode}: normal candidates {i + 1}/{len(selected)}', flush=True)
            candidates = np.concatenate(candidates)
            projection = random_projection(candidates.shape[1], cfg['bank']['coreset_projection'], cfg['seed'])
            space = candidates.astype(np.float32) @ projection
            indices = greedy_coreset(space, cfg['bank']['bank_size'], seed=cfg['seed'], device='cuda')
            bank = np.ascontiguousarray(candidates[indices])
            save_npz(bank_path, {'bank': bank, 'candidate_indices': indices}, key)
            del candidates, space
            reused = False
        model.memory_bank, model._bank_tensor, model._fitted = bank, None, True
        models[mode] = model
        records[mode] = {'bank_sha256': hash_file(bank_path), 'bank_size': len(bank), 'dimensions': bank.shape[1],
                         'normal_ids': selected, 'key': key, 'reused': reused, 'normal_profile_peak_vram_gib': peak,
                         'profile_image': largest.rel_id(index['train'].root), 'transform': transform.as_dict()}
        (output / mode / 'bank-metadata.json').write_text(json.dumps(records[mode], indent=2))
    # Both fitted banks are persisted before opening test images or features.
    (output / 'fitted-banks.json').write_text(json.dumps(records, indent=2))
    from modal_pilot import results
    results.commit()
    for split in (requested_split,):
        samples = list(index[split])
        for mode, model in models.items():
            maps, scores, sizes, natives = [], [], [], []
            for i, sample in enumerate(samples):
                identity = sample.rel_id(index[split].root)
                shard = output / mode / 'image-checkpoints' / split / f'{fingerprint(identity)[:24]}.npz'
                key = fingerprint({'bank_key': records[mode]['key'], 'bank_sha': records[mode]['bank_sha256'], 'id': identity})
                if verified(shard, key):
                    with np.load(shard, allow_pickle=False) as z:
                        raw, score, size, native = z['map'].copy(), float(z['score']), tuple(z['input'].tolist()), tuple(z['native'].tolist())
                else:
                    prediction = model.predict_raw(load_image(sample.image_path))
                    raw, score, size, native = prediction.raw_map.astype(np.float16), prediction.score, prediction.input_size, prediction.native_size
                    save_npz(shard, {'map': raw, 'score': np.array(score), 'input': np.array(size), 'native': np.array(native)}, key)
                maps.append(raw)
                scores.append(score)
                sizes.append(size)
                natives.append(native)
                if i % 40 == 0:
                    print(f'{cat}/{mode}/{split}: {i + 1}/{len(samples)}', flush=True)
            pred = SplitPredictions(split=split, ids=[s.rel_id(index[split].root) for s in samples],
                                    labels=np.array([s.label for s in samples]), defect_types=[s.defect_type for s in samples],
                                    scores=np.array(scores), raw_maps=maps, input_sizes=sizes, native_sizes=natives,
                                    mask_paths=[str(s.mask_path) if s.mask_path else None for s in samples])
            pred.save(output / mode, relative_to=root)
            results.commit()
    return {'status': 'completed', 'category': cat, 'banks': records, 'test_after_all_banks': True,
            'device': torch.cuda.get_device_name(), 'peak_vram_gib': torch.cuda.max_memory_allocated() / 2**30,
            'model_source_sha256': hash_file(__file__), 'promotion': False}
