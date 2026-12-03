"""Score cached candidates once; reuse independently replayed frozen control metrics."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import verified
from modal_round2_common import reserve_call
from modal_round3_common import attempt, source_gate
from modal_round3_query import gate

app = modal.App('mvi-round3-score-recovery', image=baseline.image)


def evaluate(cat, payload, directory, execution, fusion):
    import cv2
    import numpy as np
    from modal_pca_native_fusion import accumulators, add_scores, finish

    from inspector.utils.hashing import hash_file

    source_gate(payload)
    cv2.setNumThreads(4)
    if hash_file('/workspace/scripts/modal_round3_score_recover.py') != execution['source_sha256']:
        raise ValueError('execution revision changed')
    reference_path = Path('/results' + execution['reference_directory']) / 'result.json'
    if hash_file(reference_path) != execution['reference_result_sha256']:
        raise ValueError('independent frozen-control replay changed')
    prior = json.loads(reference_path.read_text())['categories'][cat]
    base = Path('/results' + payload['control_directory'])
    if hash_file(base / 'replay.json') != payload['control_replay_sha256']:
        raise ValueError('control map inventory changed')
    control = json.loads((base / 'replay.json').read_text())['categories'][cat]['records']
    sources = {r['id']: r for r in json.loads((Path(directory) / cat / 'inference.json').read_text())['records']}
    seven = {r['id']: r for r in payload['seven_inference'][cat]['records']}
    if set(sources) != {r['id'] for r in control} or set(seven) != set(sources):
        raise ValueError('map inventories differ')
    cfg = payload['contract']
    names = ['combined'] if fusion else cfg['map_names']
    acc = {n: accumulators(control) for n in names}
    expected = {r['id']: r for r in payload['manifests'][cat]['entries'] if r['split'] == 'test_public'}
    primary = cfg['primary_candidate']
    scale = json.loads((Path(directory) / cat / 'normal.json').read_text())['p95'][primary]
    for i, row in enumerate(control):
        new, old7 = sources[row['id']], seven[row['id']]
        if any(r['native'] != row['native'] or r['label'] != row['label'] for r in (new, old7)):
            raise ValueError('map geometry or labels differ')
        paths = [base / row['path'], Path(directory) / new['path'], Path('/results' + payload['seven_directory']) / old7['path']]
        for path, receipt in zip(paths, (row, new, old7)):
            if hash_file(path) != receipt['sha256'] or not verified(path, receipt['key']):
                raise ValueError('control/candidate map blob changed')
        with np.load(paths[1], allow_pickle=False) as z:
            maps = {n: z[n].copy() for n in cfg['map_names']}
        if fusion:
            with np.load(paths[0], allow_pickle=False) as z:
                b = z['control'].copy()
            with np.load(paths[2], allow_pickle=False) as z:
                pca = z['pca'].copy()
            f7 = b + .1 * np.minimum(np.maximum(pca - 1, 0), 3) * (b >= 1)
            maps['combined'] = f7 + .1 * np.minimum(np.maximum(maps[primary] / scale - 1, 0), 3) * (b >= 1)
        for name in names:
            add_scores(acc[name], maps[name], row, expected)
        if i % 40 == 0:
            print(f'{cat}: cached candidate-only metrics {i + 1}/{len(control)}, fusion={fusion}', flush=True)
    result = {'f7': prior['f7']} if fusion else {n: prior[n] for n in ('cnn', 'control', 'f7')}
    result.update({n: finish(a) for n, a in acc.items()})
    baseline.write_json(Path(directory) / cat / ('fusion.json' if fusion else 'evaluation.json'), result)
    baseline.results.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(cat, payload, directory, hourly, execution, fusion=False):
    return attempt(payload, directory, cat + ('-fusion-recovery' if fusion else '-score-recovery'), 600, hourly,
                   lambda: evaluate(cat, payload, directory, execution, fusion))


@app.function(cpu=.125, memory=512, timeout=3600, volumes=baseline.mounts, min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def recover(payload, directory, rates, execution):
    baseline.results.reload()
    folder, cfg = Path(directory), payload['contract']
    reserve_call(folder / 'ledger.jsonl', account=3, action='controller-score-recovery', hourly=rates['controller'], seconds=3600, cap=cfg['budget_usd'])
    status, calls = {'status': 'running', 'phase': 'cached_score_recovery', 'execution_revision': execution['revision']}, {}

    def persist():
        baseline.write_json(folder / 'status.json', status)
        baseline.write_json(folder / 'recovery-calls.json', calls)
        baseline.results.commit()

    def call(cat, fusion=False):
        status['phase'] = cat + ('-fusion-recovery' if fusion else '-score-recovery')
        invocation = worker.spawn(cat, payload, directory, rates['cpu'], execution, fusion)
        calls[status['phase']] = invocation.object_id
        persist()
        row = invocation.get()
        baseline.results.reload()
        return row

    try:
        persist()
        metrics = {}
        for cat in cfg['categories']:
            cached = execution['existing_evaluation_sha256'].get(cat)
            path = folder / cat / 'evaluation.json'
            if cached:
                if hashlib.sha256(path.read_bytes()).hexdigest() != cached:
                    raise ValueError('completed evaluation changed')
                metrics[cat] = json.loads(path.read_text())
            else:
                metrics[cat] = call(cat)
        primary = gate(metrics, cfg, cfg['primary_control'], cfg['primary_candidate'])
        cnn_ok = sum(m[cfg['primary_candidate']]['all'] - m['cnn']['all'] for m in metrics.values()) / len(metrics) >= 0
        primary['checks']['not_below_original_cnn'] = cnn_ok
        primary['passes_fusion_pilot'] = primary['passes_fusion_pilot'] and cnn_ok
        result = {'status': 'completed', 'categories': metrics, 'primary_gate': primary, 'fusion_evaluated': False,
                  'production_promotion': False, 'execution_revision': execution['revision']}
        if primary['passes_fusion_pilot']:
            fusion = {c: call(c, True) for c in cfg['categories']}
            result.update(fusion_evaluated=True, fusion=fusion, fusion_gate=gate(fusion, cfg, 'f7', 'combined'))
        baseline.write_json(folder / 'result.json', result)
        status.update(status='completed', phase='result')
    except Exception as exc:
        status.update(status='failed', error=str(exc)[:1200])
    persist()
    return status


@app.local_entrypoint()
def main(study: str = 'round3-adapter'):
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3' or study not in ('round3-adapter', 'round3-context'):
        raise ValueError('use account3 and an eligible failed scorer')
    root = baseline.REPO / 'reports/studies/modal' / study
    launch = json.loads((root / 'launch.json').read_text())
    if json.loads((root / 'status.json').read_text())['status'] != 'failed':
        raise ValueError('original study has not failed')
    final = json.loads((root / 'final-billing-and-apps.json').read_text())
    if any(int(a['tasks']) for a in final['apps']):
        raise ValueError('original tasks remain')
    reference = baseline.REPO / 'reports/studies/modal/round3-decoder'
    other = json.loads((reference / 'launch.json').read_text())
    if json.loads((reference / 'status.json').read_text())['status'] != 'completed':
        raise ValueError('independent frozen control replay unfinished')
    audit = json.loads((reference / 'final-billing-and-apps.json').read_text())
    if not all(audit['source_checks'].values()) or any(int(a['tasks']) for a in audit['apps']):
        raise ValueError('independent control replay source/shutdown audit failed')
    for key in ('control_directory', 'control_replay_sha256', 'seven_directory', 'seven_inference', 'manifests', 'diagnostic_reference'):
        if launch['payload'][key] != other['payload'][key]:
            raise ValueError('control/GT provenance differs between studies')
    execution = {'revision': 'reuse-R19-exact-control-replay-score-cached-candidates-v1',
                 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'reference_directory': other['remote_directory'],
                 'reference_result_sha256': hashlib.sha256((reference / 'result.json').read_bytes()).hexdigest(),
                 'existing_evaluation_sha256': {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*/evaluation.json')},
                 'original_call_id': launch['call_id'], 'new_feature_queries': 0, 'optimizer_steps': 0,
                 'weights_maps_thresholds_fusion_changed': False}
    rates = launch['rates']
    missing = 2 - len(execution['existing_evaluation_sha256'])
    held = json.loads((root / 'budget-ledger.json').read_text())['held_reservations_usd']
    worst = held + (missing + 2) * rates['cpu'] * 630 / 3600 + rates['controller'] * 3630 / 3600
    if worst > launch['payload']['contract']['budget_usd'] or (root / 'execution-recovery.json').exists():
        raise ValueError('recovery including conditional fusion exceeds cap or already launched')
    archive = root / 'execution-recovery'
    archive.mkdir(parents=True, exist_ok=True)
    for name in ('launch.json', 'status.json', 'final-billing-and-apps.json', 'budget-ledger.json'):
        (archive / ('initial-' + name)).write_bytes((root / name).read_bytes())
    baseline.write_json(root / 'execution-recovery.json', {**execution, 'worst_held_after_usd': worst})
    invocation = recover.spawn(launch['payload'], '/results' + launch['remote_directory'], rates, execution)
    launch.update(call_id=invocation.object_id, execution_sources={'modal_round3_score_recover.py': execution['source_sha256']}, execution_revision=execution['revision'])
    baseline.write_json(root / 'launch.json', launch)
    print(json.dumps({'call_id': invocation.object_id, 'worst_held_usd': worst, 'new_feature_queries': 0}))
