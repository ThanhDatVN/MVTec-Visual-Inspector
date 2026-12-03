"""Full-dimensional indexed residual caches from disjoint normal sources."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from modal_head_common import fingerprint, save_npz, verified


def setup(payload):
    import cv2
    import torch
    from modal_pilot import cache, data

    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    data.reload()
    cache.reload()
    seed_everything(payload['contract']['seed'])
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name in ('hf', 'wrn'):
        if hash_file(Path('/cache') / payload[name]['cache_path']) != payload[name]['sha256']:
            raise ValueError('frozen backbone checkpoint changed')
    torch.cuda.reset_peak_memory_stats()


class ResidualEncoder:
    def __init__(self):
        from inspector.data.transforms import ImageTransform
        from inspector.models.tiled_knn import TiledKNN

        self.transform = ImageTransform(mode='none', long_side=None)
        self.dino = TiledKNN(backbone='vit_huge_plus_patch16_dinov3', weights='lvd1689m', layers=(7, 15, 23, 31),
                             scale=.625, tile=640, overlap=128, compute='bf16', device='cuda', query_chunk=256, bank_chunk=512)

    def grids(self, image):
        grids = self.dino._grid(self.transform.normalize_image(image))
        if any(tuple(g.shape) != (1280, 40, 40) for g in grids):
            raise ValueError('full-dimensional fixed tile geometry changed')
        return grids

    def load_bank(self, path):
        import torch

        with np.load(path, allow_pickle=False) as z:
            self.dino.banks = [torch.as_tensor(z[f'bank{i}'].copy(), device='cuda') for i in range(4)]
            self.dino.means = [torch.as_tensor(z[f'mean{i}'].copy(), device='cuda') for i in range(4)]
            self.dino.bank_norms = [torch.as_tensor(z[f'norm{i}'].copy(), device='cuda') for i in range(4)]

    def residual(self, image, replay=False):
        import torch
        import torch.nn.functional as F
        from modal_vector_residual_model import indexed_nn

        scalar, vector, parity = [], [], []
        with torch.no_grad():
            for li, grid in enumerate(self.grids(image)):
                q = grid.reshape(1280, -1).T.contiguous()
                bank, mean, norms = self.dino.banks[li], self.dino.means[li], self.dino.bank_norms[li]
                distance, index, centered = indexed_nn(q, bank, mean, norms)
                if replay:
                    old = self.dino._nn_distance(li, q)
                    rms = float(torch.sqrt(torch.mean((distance - old).square())) / torch.sqrt(torch.mean(old.square())).clamp_min(1e-12))
                    if rms > .0001:
                        raise ValueError('full-bank indexed NN replay failed')
                    parity.append(rms)
                cosine = 1 - F.cosine_similarity(q.float(), bank[index].float() + mean.float(), dim=1)
                residual = (centered.float() - bank[index].float()).abs()
                scalar.append(torch.stack([distance / 1280, cosine], 1).T.reshape(2, 40, 40).cpu().numpy().astype(np.float16))
                vector.append(torch.cat([residual, cosine[:, None]], 1).T.reshape(1281, 40, 40).cpu().numpy().astype(np.float16))
        vectors, scalars = np.stack(vector), np.stack(scalar)
        if not np.isfinite(vectors).all() or not np.isfinite(scalars).all():
            raise ValueError('nonfinite stored residual descriptors')
        return {'vector': vectors, 'scalar': scalars}, parity


class DetailEncoder:
    def __init__(self):
        import torchvision

        from inspector.data.transforms import ImageTransform

        self.transform = ImageTransform(mode='none', long_side=None)
        self.net = torchvision.models.wide_resnet50_2(weights='IMAGENET1K_V1').eval().cuda()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.captured = {}
        self.hooks = [getattr(self.net, name).register_forward_hook(lambda _m, _i, out, name=name: self.captured.__setitem__(name, out))
                      for name in ('layer1', 'layer2')]

    def __call__(self, rgb):
        import torch

        tensor = torch.as_tensor(self.transform.normalize_image(rgb)[None], device='cuda')
        with torch.inference_mode():
            self.net(tensor)
        a, b = (self.captured[name].clone() for name in ('layer1', 'layer2'))
        self.captured.clear()
        return a, b, tensor


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def build(cat, payload, directory):
    import torch
    from modal_pilot import results
    from modal_vector_fit_common import chosen_windows, derivative, records
    from modal_vector_residual_model import crop_window

    from inspector.data.transforms import load_image
    from inspector.models.tiled_knn import density_subsample
    from inspector.utils.hashing import hash_file

    setup(payload)
    cfg = payload['contract']
    folder = Path(directory) / cat
    folder.mkdir(parents=True, exist_ok=True)
    root = Path(payload['roots'][cat])
    groups = payload['partitions'][cat]
    key = fingerprint({'payload': payload, 'category': cat, 'algorithm': 'full-vector-cache-v1'})
    entries = {r['id']: r for r in payload['manifests'][cat]['entries']}
    encoder = ResidualEncoder()
    bank_path = folder / 'bank.npz'
    bank_key = fingerprint({'key': key, 'partitions': groups['bank']})
    if not verified(bank_path, bank_key):
        pools = [[] for _ in range(4)]
        source_indices = []
        for source_index, identity in enumerate(groups['bank']):
            path = root / identity
            if hash_file(path) != entries[identity]['sha256'] or '/train/good/' not in identity:
                raise ValueError('bank source is not a verified normal original')
            image = load_image(path)
            for wi, window in enumerate(chosen_windows(*image.shape[:2], identity, cfg['bank']['windows_per_original_max'])):
                shard = folder / 'bank-candidates' / f'{source_index:03d}-{wi}.npz'
                shard_key = fingerprint({'bank_key': bank_key, 'id': identity, 'window': window})
                if verified(shard, shard_key):
                    features = load_arrays(shard)['features']
                else:
                    grids = encoder.grids(crop_window(image, window))
                    features = torch.stack(grids).cpu().numpy().astype(np.float16)
                    save_npz(shard, {'features': features}, shard_key)
                for li in range(4):
                    pools[li].append(features[li].reshape(1280, -1).T.copy())
                source_indices.extend([source_index] * 1600)
            results.commit()
            if source_index % 8 == 0:
                print(f'{cat}: normal bank originals {source_index + 1}/48', flush=True)
        arrays = {}
        for li in range(4):
            candidates = np.concatenate(pools[li])
            pools[li] = []
            selected = density_subsample(candidates, 10000, k=100, subset=4096, device='cuda', seed=cfg['seed'] + li)
            bank = torch.as_tensor(candidates[selected], device='cuda')
            mean = bank.float().mean(0)
            bank = (bank.float() - mean).half()
            arrays.update({f'bank{li}': bank.cpu().numpy(), f'mean{li}': mean.half().cpu().numpy(),
                           f'norm{li}': bank.float().square().sum(1).cpu().numpy(),
                           f'source{li}': np.asarray(source_indices, dtype=np.int16)[selected], f'candidate{li}': selected})
            del candidates, bank
        save_npz(bank_path, arrays, bank_key)
        del arrays, pools
    encoder.load_bank(bank_path)
    bank_sha = hash_file(bank_path)
    from modal_baseline import write_json
    write_json(folder / 'bank-metadata.json', {'key': bank_key, 'sha256': bank_sha, 'source_ids': groups['bank'],
                                              'rows_per_layer': [len(b) for b in encoder.dino.banks], 'dimensions': 1280})
    results.commit()
    rows = []
    parity = None
    current_id, crop = None, None
    for i, record in enumerate(records(groups)):
        identity, kind = record['id'], record['kind']
        if current_id != identity:
            if hash_file(root / identity) != entries[identity]['sha256']:
                raise ValueError('head source changed after preparation')
            image = load_image(root / identity)
            crop = crop_window(image, chosen_windows(*image.shape[:2], identity)[0])
            current_id = identity
        target = folder / 'features' / record['role'] / f'{fingerprint([identity, kind])[:24]}.npz'
        shard_key = fingerprint({'cache_key': key, 'bank_sha': bank_sha, 'record': record})
        if not verified(target, shard_key):
            rgb, mask = derivative(crop, cat, identity, kind)
            arrays, rms = encoder.residual(rgb, replay=parity is None and record['role'] == 'head_train' and kind == 'normal')
            if rms:
                parity = rms
            arrays.update({'rgb': rgb, 'mask': mask.astype(np.uint8), 'id': np.array(identity),
                           'role': np.array(record['role']), 'kind': np.array(kind)})
            save_npz(target, arrays, shard_key)
        rows.append({**record, 'relative_path': target.relative_to(folder).as_posix(), 'key': shard_key,
                     'sha256': hash_file(target)})
        if i % 5 == 4:
            results.commit()
        if i % 16 == 0:
            print(f'{cat}: residual feature records {i + 1}/224', flush=True)
    if parity is None:
        identity = groups['head_train'][0]
        image = load_image(root / identity)
        _, parity = encoder.residual(crop_window(image, chosen_windows(*image.shape[:2], identity)[0]), replay=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    if peak > 20:
        raise ValueError('full cache build exceeds the registered VRAM gate')
    row = {'status': 'cached', 'category': cat, 'cache_key': key, 'records': rows,
           'bank_sha256': bank_sha, 'nn_relative_rms': parity, 'peak_vram_gib': peak,
           'test_features_opened': 0, 'normal_originals': 96, 'source_roles': groups}
    write_json(folder / 'cache.json', row)
    results.commit()
    return {k: v for k, v in row.items() if k != 'records'}
