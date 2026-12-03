"""Normal-only low-rank adaptation and bottleneck reconstruction ablations."""

from __future__ import annotations

import json
from pathlib import Path

import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round3_common import load_pool, source_gate


def networks(mode):
    import torch.nn as nn
    import torch.nn.functional as F

    if mode == 'adapter':
        class Adapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.down = nn.Linear(512, 64, bias=False)
                self.up = nn.Linear(64, 512, bias=False)
                nn.init.orthogonal_(self.down.weight)
                nn.init.zeros_(self.up.weight)

            def forward(self, x):
                return F.normalize(x + self.up(self.down(x)), dim=1)
        return {'adapter': Adapter()}
    plain = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.), nn.Linear(128, 512))
    noisy = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Dropout(.2), nn.Linear(128, 512))
    noisy.load_state_dict(plain.state_dict())
    return {'plain': plain, 'noisy': noisy}


def read_pairs(cat, payload):
    import numpy as np

    from inspector.utils.hashing import hash_file

    source = Path('/results' + payload['pairs_directory'])
    receipt = payload['pairs_receipts'][cat]
    if not receipt['passed'] or len(receipt['records']) != 64:
        raise ValueError('normal pairs gate not passed')
    groups = {r: {n: [] for n in ('regular', 'gain075', 'gain125')} for r in ('fit', 'holdout')}
    for row in receipt['records']:
        path = source / row['path']
        if hash_file(path) != row['sha256'] or not verified(path, row['key']):
            raise ValueError('normal pair features changed')
        with np.load(path, allow_pickle=False) as z:
            for name in groups[row['role']]:
                groups[row['role']][name].append(z[name].copy())
    return {r: {n: np.concatenate(v).astype(np.float32) for n, v in g.items()} for r, g in groups.items()}


def fit(cat, payload, directory):
    import torch
    import torch.nn.functional as F

    from inspector.utils.hashing import hash_file
    from inspector.utils.seed import seed_everything

    source_gate(payload)
    seed_everything(0)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = payload['contract']
    groups = read_pairs(cat, payload)
    arrays = {r: {n: F.normalize(torch.as_tensor(v, device='cuda'), dim=1) for n, v in g.items()} for r, g in groups.items()}
    fit_x, hold = arrays['fit'], arrays['holdout']
    mode = cfg['mode']
    nets = {n: net.cuda() for n, net in networks(mode).items()}
    fit_count = len(fit_x['regular'])
    hold_idx = torch.linspace(0, len(hold['regular']) - 1, 4096, device='cuda').long()
    hr = hold['regular'][hold_idx]
    hg = torch.cat([hold['gain075'][hold_idx], hold['gain125'][hold_idx]])
    teacher_relation = hr[:256] @ hr[:256].T
    for net in nets.values():
        net.eval()
    with torch.no_grad():
        if mode == 'adapter':
            probe_error = float((nets['adapter'](hr) - hr).abs().max())
            if probe_error > 1e-6:
                raise ValueError('near-identity adapter initialization failed')
        else:
            probe_error = float((nets['plain'](hr) - nets['noisy'](hr)).abs().max())
            if probe_error != 0:
                raise ValueError('matched decoder initialization/eval dropout failed')

    def measure(net):
        net.eval()
        with torch.no_grad():
            if mode == 'adapter':
                a, b = net(hr).repeat(2, 1), net(hg)
                inv = (1 - F.cosine_similarity(a, b)).mean()
                regular = net(hr[:256])
                relation = (regular @ regular.T - teacher_relation).square().mean()
                return {'loss': float(inv + 10 * relation), 'invariance': float(inv), 'relation_mse': float(relation),
                        'mean_feature_std': float(net(hr).std(0).mean())}
            target = torch.cat([hr, hg])
            loss = (1 - F.cosine_similarity(net(target), target)).mean()
            return {'loss': float(loss), 'mean_feature_std': float(F.normalize(net(hr), dim=1).std(0).mean())}

    receipts, states = {}, {}
    torch.cuda.reset_peak_memory_stats()
    for name, net in nets.items():
        seed_everything(0)
        sampling = torch.Generator(device='cuda').manual_seed(0)
        initial = measure(net)
        best, best_step, best_state, history = initial['loss'], 0, None, []
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['learning_rate'], weight_decay=.0001)
        for step in range(1, cfg['steps'] + 1):
            net.train()
            indices = torch.randint(fit_count, (cfg['batch_size'],), device='cuda', generator=sampling)
            r = fit_x['regular'][indices]
            choose = torch.randint(2, (len(indices), 1), device='cuda', generator=sampling).bool()
            g = torch.where(choose, fit_x['gain075'][indices], fit_x['gain125'][indices])
            if mode == 'adapter':
                a, b = net(r), net(g)
                inv = (1 - F.cosine_similarity(a, b)).mean()
                relation = (a[:256] @ a[:256].T - r[:256] @ r[:256].T).square().mean()
                loss = inv + 10 * relation
            else:
                # The same sampled normal patches and gains train both decoder arms.
                target = torch.where(torch.randint(3, (len(indices), 1), device='cuda', generator=sampling) == 0, r, g)
                loss = (1 - F.cosine_similarity(net(target), target)).mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError('nonfinite normal-only loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            if step % 100 == 0:
                measured = measure(net)
                history.append({'step': step, 'train_loss': float(loss.detach()), **measured})
                if measured['loss'] < best:
                    best, best_step = measured['loss'], step
                    best_state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        if best_state is None:
            raise ValueError('no improvement on held-out normal originals')
        net.load_state_dict({k: torch.as_tensor(v, device='cuda') for k, v in best_state.items()})
        final = measure(net)
        passed = best_step > 0 and final['loss'] <= initial['loss'] * cfg['maximum_holdout_loss_ratio'] and final['mean_feature_std'] > .0001
        if mode == 'adapter':
            passed = passed and final['relation_mse'] <= .0025
        receipts[name] = {'passed': passed, 'initial': initial, 'selected': final, 'selected_step': best_step,
                          'history': history, 'selection': 'minimum held-out normal loss, checkpoints100..1000; no public access'}
        states.update({name + '/' + k: v for k, v in best_state.items()})
        print(f'{cat}/{name}: held normal loss {initial["loss"]:.6f}->{final["loss"]:.6f}, step {best_step}', flush=True)
    path = Path(directory) / cat / 'weights.npz'
    key = fingerprint({'payload': payload['identity'], 'cat': cat})
    save_npz(path, states, key)
    peak = torch.cuda.max_memory_allocated() / 2**30
    result = {'status': 'completed', 'passed': all(r['passed'] for r in receipts.values()) and peak <= 20,
              'models': receipts, 'key': key, 'sha256': hash_file(path), 'peak_vram_gib': peak,
              'fit_originals': 48, 'holdout_originals': 16, 'optimizer_steps_per_head': cfg['steps'],
              'test_images_opened': 0, 'validation_images_opened': 0, 'fit_holdout_disjoint_by_original': True}
    result['initial_identity_or_matched_eval_max_error'] = probe_error
    baseline.write_json(Path(directory) / cat / 'fit-receipt.json', result)
    baseline.results.commit()
    return {'passed': result['passed']}


def make_scorer(cat, payload, directory):
    import numpy as np
    import torch
    import torch.nn.functional as F

    from inspector.utils.hashing import hash_file

    cfg = payload['contract']
    folder = Path(directory) / cat
    row = json.loads((folder / 'fit-receipt.json').read_text())
    path = folder / 'weights.npz'
    if not row['passed'] or hash_file(path) != row['sha256'] or not verified(path, row['key']):
        raise ValueError('normal neural fit gate not passed or weights changed')
    nets = networks(cfg['mode'])
    with np.load(path, allow_pickle=False) as z:
        for name, net in nets.items():
            net.load_state_dict({k: torch.as_tensor(z[name + '/' + k].copy()) for k in net.state_dict()})
            net.cuda().eval().requires_grad_(False)
    banks = {}
    if cfg['mode'] == 'adapter':
        pool, indices, _ = load_pool(cat, payload)
        # Same coreset point identities, filtered to the 48 training originals.
        indices = indices[indices // 1024 < 48]
        points = F.normalize(torch.as_tensor(pool[indices], device='cuda', dtype=torch.float32), dim=1)
        banks = {'cosine': points, 'adapter': nets['adapter'](points).detach()}

    def score(q, grid):
        unit = F.normalize(q, dim=1)
        output = {n: [] for n in cfg['map_names']}
        for start in range(0, len(q), 1024):
            x = unit[start:start + 1024]
            if cfg['mode'] == 'adapter':
                representations = {'cosine': x, 'adapter': nets['adapter'](x)}
                for name, z in representations.items():
                    output[name].append((2 - 2 * (z @ banks[name].T).max(1).values).clamp_min(0).sqrt())
            else:
                for name, net in nets.items():
                    output[name].append((1 - F.cosine_similarity(net(x), x)).clamp_min(0))
        output = {n: torch.cat(v) for n, v in output.items()}
        return output, {'passed': all(bool(torch.isfinite(v).all()) for v in output.values()),
                        'bank_size': len(banks['cosine']) if banks else 0,
                        'bank_originals': 48 if banks else 0, 'holdout_originals_outside_bank': True}
    return score, cfg['map_names']
