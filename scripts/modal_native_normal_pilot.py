"""Normal-gated native scorer query/evaluation and one conditional bounded fusion."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, verified
from modal_round2_common import reserve_call
from modal_vector_residual_smoke import attempt

app = modal.App('mvi-native-normal-query', image=baseline.image)
ROOT = baseline.REPO / 'reports/studies/modal/native-normal-models'


def gate(rows, rules, control, candidate):
    from modal_pca_native_fusion_report import decision

    result = {'replay_passed': True, 'categories': {c: {'control': r[control], 'candidate': r[candidate]} for c, r in rows.items()}}
    cfg = {'categories': ['sheet_metal', 'wallplugs'], 'decision': {
        'macro_aupro_delta_min': rules['macro_delta_min'], 'worst_category_aupro_delta_min': rules['worst_category_delta_min'],
        'regular_shift_macro_delta_min': rules['regular_shift_macro_delta_min']}}
    return decision(result, cfg)


def evaluate(cat, payload, directory, fusion=False):
    import numpy as np
    from modal_native_normal_query import source_gate
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    source_gate(payload)
    control_root = Path('/results' + payload['control_directory'])
    source_path = control_root / 'replay.json'
    if hash_file(source_path) != payload['control_replay_sha256']:
        raise ValueError('frozen control receipt changed')
    control = json.loads(source_path.read_text())['categories'][cat]['records']
    folder = Path(directory) / cat
    inference = json.loads((folder / 'inference.json').read_text())
    sources = {r['id']: r for r in inference['records']}
    if set(sources) != {r['id'] for r in control}:
        raise ValueError('query/control identities differ')
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    names = ('bounded_fusion',) if fusion else ('cnn', 'control', 'global', 'local', 'oas')
    acc = {k: accumulators(control) for k in names}
    scale = json.loads((folder / 'normal.json').read_text())['p95']['local']
    for i, row in enumerate(control):
        new = sources[row['id']]
        if row['native'] != new['native'] or row['label'] != new['label']:
            raise ValueError('query geometry or label differs')
        old_path, new_path = control_root / row['path'], Path(directory) / new['path']
        if hash_file(old_path) != row['sha256'] or hash_file(new_path) != new['sha256'] or not verified(new_path, new['key']):
            raise ValueError('scored map blob changed')
        with np.load(old_path, allow_pickle=False) as z:
            maps = {'cnn': z['cnn'].copy(), 'control': z['control'].copy()}
        with np.load(new_path, allow_pickle=False) as z:
            maps.update({k: z[k].copy() for k in ('global', 'local', 'oas')})
        if any(v.shape != maps['control'].shape or not np.isfinite(v).all() for v in maps.values()):
            raise ValueError('unaligned or invalid quarter maps')
        if fusion:
            b = maps['control']
            maps['bounded_fusion'] = b + .1 * np.minimum(np.maximum(maps['local'] / scale - 1, 0), 3) * (b >= 1)
        for name in names:
            add_scores(acc[name], maps[name], row, expected)
        if i % 40 == 0:
            print(f'{cat}: {"fusion" if fusion else "scorer"} evaluation {i + 1}/{len(control)}', flush=True)
    metrics = {k: finish(a) for k, a in acc.items()}
    if not fusion:
        for name in ('cnn', 'control'):
            old = payload['diagnostic_reference']['categories'][cat]['aupro_005'][name]
            if any(abs(metrics[name][s] - old[s]) > 1e-10 for s in old):
                raise ValueError('frozen CNN/control did not replay exactly')
    baseline.write_json(folder / ('fusion.json' if fusion else 'evaluation.json'), metrics)
    baseline.results.commit()
    return metrics


@app.function(gpu='A10', cpu=4, memory=32768, timeout=600, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    from modal_native_normal_query import compute

    return attempt(payload, directory, cat + '-normal', 600, hourly, lambda: compute(cat, 'validation', payload, directory))


@app.function(gpu='A10', cpu=4, memory=32768, timeout=900, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    from modal_native_normal_query import compute

    return attempt(payload, directory, cat + '-public', 900, hourly, lambda: compute(cat, 'test_public', payload, directory))


@app.function(cpu=4, memory=16384, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def score(cat, payload, directory, hourly, fusion=False):
    return attempt(payload, directory, cat + ('-fusion' if fusion else '-score'), 900, hourly,
                   lambda: evaluate(cat, payload, directory, fusion))


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(payload, directory, rates):
    baseline.results.reload()
    folder = Path(directory)
    cfg = payload['contract']
    status = {'status': 'running', 'phase': 'normal', 'production_promotion': False}
    calls = {}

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
        reserve_call(folder / 'ledger.jsonl', account=3, action='controller', hourly=rates['controller'],
                     seconds=10800, cap=cfg['budget_usd'])
        persist()
        normals = [call(normal, c + '-normal', c, payload, directory, rates['gpu']) for c in cfg['categories']]
        if not all(r['passed'] for r in normals):
            status.update(status='completed', phase='stopped_normal_gate')
            persist()
            return status
        for cat in cfg['categories']:
            call(public, cat + '-public', cat, payload, directory, rates['gpu'])
        metrics = {cat: call(score, cat + '-score', cat, payload, directory, rates['cpu']) for cat in cfg['categories']}
        primary = gate(metrics, cfg['standalone_gate'], 'cnn', 'local')
        result = {'status': 'completed', 'categories': metrics, 'primary_gate': primary,
                  'fusion_evaluated': False, 'production_promotion': False, 'masks_generated': 0}
        baseline.write_json(folder / 'standalone.json', result)
        baseline.results.commit()
        if primary['passes_fusion_pilot']:
            fusion = {cat: call(score, cat + '-fusion', cat, payload, directory, rates['cpu'], True) for cat in cfg['categories']}
            rows = {c: {'control': metrics[c]['control'], 'bounded_fusion': fusion[c]['bounded_fusion']} for c in cfg['categories']}
            result.update(fusion_evaluated=True, fusion=rows, fusion_gate=gate(rows, cfg['fusion_gate'], 'control', 'bounded_fusion'))
        baseline.write_json(folder / 'result.json', result)
        status.update(status='completed', phase='scorer_and_conditional_fusion_result')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    cfg = json.loads((baseline.REPO / 'configs/experiments/modal/native-normal-query-v1.json').read_text())
    fit = json.loads((ROOT / 'fit-launch.json').read_text())
    fitted = json.loads((ROOT / 'fit-result.json').read_text())
    if not fitted['passed']:
        raise ValueError('normal fit gate failed')
    prior = baseline.REPO / 'reports/studies/modal'
    native = json.loads((prior / 'native-cnn-pilot/launch.json').read_text())
    control = json.loads((prior / 'pca-native-fusion/launch.json').read_text())
    names = ['modal_native_normal_models.py', 'modal_native_normal_query.py', 'modal_native_normal_pilot.py',
             'modal_pca_native_fusion.py', 'modal_pca_native_fusion_report.py']
    payload = {'contract': cfg, 'fit': {'remote_directory': fit['remote_directory']}, 'fit_result': fitted,
               'native': {'remote_directory': native['remote_directory']}, 'native_info': fit['payload']['native_info'],
               'checkpoint': native['payload']['checkpoint'], 'manifests': native['payload']['manifests'],
               'control_directory': control['remote_directory'],
               'control_replay_sha256': hashlib.sha256((prior / 'pca-native-fusion/replay.json').read_bytes()).hexdigest(),
               'diagnostic_reference': json.loads((prior / 'fusion-source-diagnostic/result.json').read_text()),
               'sources': {n: hashlib.sha256((baseline.REPO / 'scripts' / n).read_bytes()).hexdigest() for n in names}}
    if payload['sources']['modal_native_normal_models.py'] != fit['payload']['sources']['modal_native_normal_models.py']:
        raise ValueError('normal model implementation changed after fitting')
    payload['identity'] = fingerprint(payload)
    workspace = modal.Workspace.from_context()
    if cfg['prior_account_caps_usd'] + cfg['budget_usd'] > cfg['account_allocation_usd'] or float(workspace.billing.summary().metered_cost) + cfg['budget_usd'] > cfg['account_main_usd']:
        raise ValueError('account budget exceeded')
    live = workspace.billing.rates()
    cpu, mem, gpu = (float(live[k]) for k in ('cpu_hour_cost', 'mem_gib_hour_cost', 'gpu_hour_cost_a10g'))
    rates = {'cpu': 4 * cpu + 16 * mem, 'gpu': gpu + 4 * cpu + 32 * mem, 'controller': .125 * cpu + .5 * mem}
    planned = 2 * rates['gpu'] * (630 + 930) / 3600 + 4 * rates['cpu'] * 930 / 3600 + rates['controller'] * 10830 / 3600
    if planned > cfg['budget_usd'] or (ROOT / 'query-launch.json').exists():
        raise ValueError('planned calls exceed budget or existing launch requires inspection')
    directory = '/results/native-normal-query/' + payload['identity'][:20]
    call = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'query-launch.json', {'remote_directory': directory.removeprefix('/results'),
                         'call_id': call.object_id, 'payload': payload, 'rates': rates, 'planned_reservations_usd': planned})
    print(json.dumps({'call_id': call.object_id, 'cap_usd': cfg['budget_usd'], 'planned_usd': planned}))
