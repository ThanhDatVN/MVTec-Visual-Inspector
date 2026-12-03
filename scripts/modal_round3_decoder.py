"""Source-pinned normal-only neural feature pilot with matched controls."""
from __future__ import annotations

import json
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint
from modal_round2_common import reserve_call
from modal_round3_common import attempt, launch_payload
from modal_round3_neural import fit, make_scorer
from modal_round3_query import evaluate, gate, query

app = modal.App('mvi-round3-decoder', image=baseline.image)
STUDY = 'round3-decoder'
ROOT = baseline.REPO / 'reports/studies/modal' / STUDY

@app.function(gpu='A10', cpu=4, memory=32768, timeout=300, volumes=baseline.mounts, env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def fit_worker(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-fit', 300, hourly, lambda: fit(cat, payload, directory))


@app.function(gpu='A10', cpu=4, memory=32768, timeout=300, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def normal(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-normal', 300, hourly, lambda: query(cat, 'validation', payload, directory, make_scorer))


@app.function(gpu='A10', cpu=4, memory=32768, timeout=600, volumes=baseline.mounts,
              env={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def public(cat, payload, directory, hourly):
    return attempt(payload, directory, cat + '-public', 600, hourly, lambda: query(cat, 'test_public', payload, directory, make_scorer))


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
        fits = [call(fit_worker, c + '-fit', c, payload, directory, rates['gpu']) for c in cfg['categories']]
        if not all(r['passed'] for r in fits):
            status.update(status='completed', phase='stopped_normal_fit_gate')
            persist()
            return status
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
    names = ['modal_round3_common.py', 'modal_round3_neural.py', 'modal_round3_query.py',
             Path(__file__).name, 'modal_pca_native_fusion.py', 'modal_pca_native_fusion_report.py']
    payload, rates, audit = launch_payload(STUDY, names)
    pairs_root = baseline.REPO / 'reports/studies/modal/round3-normal-pairs'
    pairs = json.loads((pairs_root / 'launch.json').read_text())
    result = json.loads((pairs_root / 'result.json').read_text())
    if not result['passed']:
        raise ValueError('normal feature pairs gate not passed')
    payload['pairs_directory'] = pairs['remote_directory']
    payload['pairs_receipts'] = {c: json.loads((pairs_root / c / 'pairs-receipt.json').read_text()) for c in payload['contract']['categories']}
    payload['identity'] = fingerprint({k: v for k, v in payload.items() if k != 'identity'})
    planned = 2 * rates['gpu'] * (330 + 330 + 630) / 3600 + 4 * rates['cpu'] * 430 / 3600 + rates['controller'] * 7230 / 3600
    if planned > payload['contract']['budget_usd'] or (ROOT / 'launch.json').exists():
        raise ValueError('budget exceeded or launch already exists')
    directory = '/results/' + STUDY + '/' + payload['identity'][:20]
    invocation = pipeline.spawn(payload, directory, rates)
    baseline.write_json(ROOT / 'launch.json', {'remote_directory': directory.removeprefix('/results'), 'call_id': invocation.object_id,
                         'payload': payload, 'rates': rates, 'planned_usd': planned, 'budget_reconciliation': audit})
    print(json.dumps({'call_id': invocation.object_id, 'cap_usd': payload['contract']['budget_usd'], 'planned_usd': planned}))
