"""CPR-inspired image and spatial retrieval, with a matched full-pool control."""

from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz, verified
from modal_round2_common import reserve_call
from modal_round3_common import attempt, launch_payload, load_pool, source_gate
from modal_round3_query import evaluate, gate, query

app = modal.App('mvi-round3-context', image=baseline.image)
STUDY = 'round3-context'
ROOT = baseline.REPO / 'reports/studies/modal' / STUDY


def fit(cat, payload, directory):
    import numpy as np
    from modal_native_cnn_training import lattice_indices
    from modal_native_normal_models import cluster_normal
    from PIL import Image

    from inspector.utils.hashing import hash_file

    source_gate(payload)
    baseline.data.reload()
    x, _, receipts = load_pool(cat, payload)
    unit = x.astype(np.float64)
    unit /= np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12)
    cfg = payload['contract']
    centers, labels, subset = cluster_normal(unit, 16, 8192, 50, 0)
    hist = np.asarray([np.bincount(labels[i * 1024:(i + 1) * 1024], minlength=16) / 1024 for i in range(64)])
    coords = []
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'train'}
    for row in receipts:
        p = Path('/data/native-cnn') / cat / 'data' / row['id']
        if hash_file(p) != expected[row['id']]['sha256']:
            raise ValueError('normal reference RGB changed')
        with Image.open(p) as image:
            w, h = image.size
        grid = ((h + 7) // 8, (w + 7) // 8)
        index = lattice_indices(grid)
        coords.append(np.stack([((index // grid[1]) + .5) / grid[0], ((index % grid[1]) + .5) / grid[1]], 1))
    path = Path(directory) / cat / 'retrieval.npz'
    key = fingerprint({'payload': payload['identity'], 'cat': cat, 'candidates': receipts})
    save_npz(path, {'centers': centers.astype(np.float32), 'histograms': hist.astype(np.float32),
                    'coordinates': np.concatenate(coords).astype(np.float32), 'subset': subset}, key)
    row = {'passed': True, 'key': key, 'sha256': hash_file(path), 'normal_originals': 64,
           'normal_descriptors': len(x), 'histogram_bins': cfg['histogram_bins'], 'test_images_opened': 0}
    baseline.write_json(Path(directory) / cat / 'fit-receipt.json', row)
    baseline.results.commit()
    return row


def make_scorer(cat, payload, directory):
    import numpy as np
    import torch
    import torch.nn.functional as F

    from inspector.utils.hashing import hash_file

    cfg = payload['contract']
    folder = Path(directory) / cat
    row = json.loads((folder / 'fit-receipt.json').read_text())
    path = folder / 'retrieval.npz'
    if hash_file(path) != row['sha256'] or not verified(path, row['key']):
        raise ValueError('retrieval fit changed')
    x, _, _ = load_pool(cat, payload)
    bank = torch.as_tensor(x, device='cuda', dtype=torch.float32)
    bank_norm = bank.square().sum(1)
    with np.load(path, allow_pickle=False) as z:
        centers, hist, coords = [torch.as_tensor(z[n].copy(), device='cuda', dtype=torch.float32) for n in ('centers', 'histograms', 'coordinates')]
    source = torch.arange(64, device='cuda').repeat_interleave(1024)

    def score(q, grid):
        unit = F.normalize(q, dim=1)
        assign = (unit.square().sum(1)[:, None] + centers.square().sum(1)[None] - 2 * unit @ centers.T).argmin(1)
        histogram = torch.bincount(assign, minlength=16).float() / len(q)
        chi = ((hist - histogram).square() / (hist + histogram + 1e-12)).sum(1)
        selected = torch.argsort(chi, stable=True)[:cfg['reference_images']]
        image_mask = (source[:, None] == selected[None]).any(1)
        y = (torch.arange(grid[0], device='cuda').float() + .5) / grid[0]
        xcoord = (torch.arange(grid[1], device='cuda').float() + .5) / grid[1]
        yy, xx = torch.meshgrid(y, xcoord, indexing='ij')
        query_coords = torch.stack([yy.flatten(), xx.flatten()], 1)
        output = {n: [] for n in cfg['map_names']}
        fallback = {'spatial': 0, 'context': 0}
        for start in range(0, len(q), cfg['query_chunk']):
            a = q[start:start + cfg['query_chunk']]
            d = (a.square().sum(1)[:, None] + bank_norm[None] - 2 * a @ bank.T).clamp_min(0)
            nearest = d.min(1).values
            output['global'].append(nearest.sqrt())
            qc = query_coords[start:start + len(a)]
            spatial = (qc[:, None] - coords[None]).square().sum(2) <= cfg['spatial_radius']**2
            for name, mask in (('spatial', spatial), ('context', spatial & image_mask[None])):
                values = d.masked_fill(~mask, torch.inf).min(1).values
                missing = ~torch.isfinite(values)
                fallback[name] += int(missing.sum())
                output[name].append(torch.where(missing, nearest, values).sqrt())
        output = {n: torch.cat(v) for n, v in output.items()}
        # Independent direct F64 normal arithmetic probe, with no feature labels.
        a, b = q[:8].double(), bank[:64].double()
        direct = (a[:, None] - b[None]).square().sum(2).sqrt()
        fast = (q[:8].square().sum(1)[:, None] + bank_norm[:64][None] - 2 * q[:8] @ bank[:64].T).clamp_min(0).sqrt().double()
        rms = float((fast - direct).square().mean().sqrt() / direct.square().mean().sqrt().clamp_min(1e-12))
        fractions = {n: v / len(q) for n, v in fallback.items()}
        passed = rms <= .001 and max(fractions.values()) <= cfg['maximum_fallback_fraction']
        return output, {'passed': passed, 'fallback_fraction': fractions, 'direct_f64_relative_rms': rms,
                        'reference_original_indices': selected.cpu().tolist(), 'bank_size': len(bank)}
    return score, cfg['map_names']


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def fit_worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-fit', 300, hourly, lambda: fit(cat, payload, directory))


@app.function(gpu='A10', cpu=4, memory=32768, timeout=400, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-normal', 400, hourly, lambda: query(cat, 'validation', payload, directory, make_scorer))


@app.function(gpu='A10', cpu=4, memory=32768, timeout=1100, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-public', 1100, hourly, lambda: query(cat, 'test_public', payload, directory, make_scorer))


@app.function(cpu=4, memory=16384, timeout=400, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly, fusion=False):
    return attempt(payload, directory, cat + ('-fusion' if fusion else '-score'), 400, hourly, lambda: evaluate(cat, payload, directory, fusion))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    folder, cfg = Path(directory), payload['contract']
    reserve_call(folder / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'], seconds=7200, cap=cfg['budget_usd'])
    status, calls = {'status': 'running', 'phase': 'fit'}, {}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.write_json(folder / 'calls.json', calls)
        baseline.results.commit()

    def call(function, name, *args):
        invocation = function.spawn(*args)
        calls[name] = invocation.object_id
        status['phase'] = name
        persist()
        result = invocation.get()
        baseline.results.reload()
        return result

    try:
        persist()
        for cat in cfg['categories']:
            call(fit_worker, cat + '-fit', cat, payload, directory, rates['cpu'])
        normals = [call(normal, c + '-normal', c, payload, directory, rates['gpu']) for c in cfg['categories']]
        if not all(r['passed'] for r in normals):
            status.update(status='completed', phase='stopped_normal_gate')
            persist()
            return status
        for cat in cfg['categories']:
            call(public, cat + '-public', cat, payload, directory, rates['gpu'])
        metrics = {c: call(score, c + '-score', c, payload, directory, rates['cpu']) for c in cfg['categories']}
        primary = gate(metrics, cfg, cfg['primary_control'], cfg['primary_candidate'])
        cnn_ok = sum(m[cfg['primary_candidate']]['all'] - m['cnn']['all'] for m in metrics.values()) / len(metrics) >= 0
        primary['checks']['not_below_original_cnn'] = cnn_ok
        primary['passes_fusion_pilot'] = primary['passes_fusion_pilot'] and cnn_ok
        result = {'status': 'completed', 'categories': metrics, 'primary_gate': primary,
                  'fusion_evaluated': False, 'production_promotion': False}
        baseline.write_json(folder / 'standalone.json', result)
        baseline.results.commit()
        if primary['passes_fusion_pilot']:
            fusion = {c: call(score, c + '-fusion', c, payload, directory, rates['cpu'], True) for c in cfg['categories']}
            result.update(fusion_evaluated=True, fusion=fusion, fusion_gate=gate(fusion, cfg, 'f7', 'combined'))
        baseline.write_json(folder / 'result.json', result)
        status.update(status='completed', phase='result')
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main():
    names = ['modal_round3_common.py', 'modal_round3_context.py', 'modal_round3_query.py',
             'modal_native_cnn_training.py', 'modal_native_normal_models.py', 'modal_pca_native_fusion.py', 'modal_pca_native_fusion_report.py']
    payload, rates, audit = launch_payload(STUDY, names)
    planned = 2 * rates['gpu'] * 1560 / 3600 + 6 * rates['cpu'] * 430 / 3600 + rates['controller'] * 7230 / 3600
    if planned > payload['contract']['budget_usd'] or (ROOT / 'launch.json').exists():
        raise ValueError('budget exceeded or launch already exists')
    directory = '/results/' + STUDY + '/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'budget_reconciliation': audit})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': payload['contract']['budget_usd'], 'planned_usd': planned}))
