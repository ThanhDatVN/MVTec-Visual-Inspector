"""Report one fixed PCA/CNN composition against its replayed R3 control."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path('reports/studies/modal/pca-native-fusion')


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


def decision(result, cfg):
    rows = result['categories']
    checks = {'control_replay': result['replay_passed'], 'all_categories': set(rows) == set(cfg['categories'])}
    if not all(checks.values()):
        return {'passes_fusion_pilot': False, 'checks': checks}
    means = {s: {m: sum(r[m][s] for r in rows.values()) / len(rows) for m in ('control', 'candidate')} for s in ('all', 'regular', 'shift')}
    delta = {s: m['candidate'] - m['control'] for s, m in means.items()}
    per_category = {c: r['candidate']['all'] - r['control']['all'] for c, r in rows.items()}
    rules = cfg['decision']
    checks.update(macro_aupro=delta['all'] >= rules['macro_aupro_delta_min'],
                  worst_category=min(per_category.values()) >= rules['worst_category_aupro_delta_min'],
                  regular_shift=min(delta[s] for s in ('regular', 'shift')) >= rules['regular_shift_macro_delta_min'])
    return {'means': means, 'macro_deltas': delta, 'per_category_deltas': per_category,
            'checks': checks, 'passes_fusion_pilot': all(checks.values())}


def main():
    launch, status, result, replayed = (read(ROOT / p) for p in ('launch.json', 'status.json', 'result.json', 'replay.json'))
    cfg = launch['payload']['contract']
    ledger = Path('artifacts/modal/pca-native-fusion/ledger.jsonl')
    reservations = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
    attempts = [read(p) for p in (ROOT / 'attempts').glob('*.json')]
    measured = {s: sum(r['seconds'] * r['hourly_usd'] / 3600 for r in attempts if r['status'] == s) for s in ('completed', 'failed')}
    summary = {'status': status, 'budget_usd': cfg['budget_usd'], 'reserved_usd': sum(r['reserved_usd'] for r in reservations),
               'active_compute_usd': measured, 'production_promotion': False, 'top100_rank_established': False,
               'historical_rice_gate': 'failed', 'protocol_commit': 'bde6ab2', 'import_fix_commit': '75d9e07'}
    (ROOT / 'budget-ledger.json').write_text(json.dumps(reservations, indent=2), encoding='utf-8')
    lines = ['# Fixed PCA and native CNN map composition', '',
             '2026-12-03, Asia/Saigon. Post-result exploratory development on sheet_metal and wallplugs.', '',
             f"Execution: **{status['status']}**, phase `{status.get('phase', '')}`.", '',
             '## One registered composition', '',
             'The R5 PCA signal improved a weak, matched DINO control but remained below the stronger M02 fused context.',
             'This follow-up retains the existing R3 native CNN bank, predictions, sigma-4-native smoothing and normal P95.',
             'Control is the original max(CNN/P95, DINO/P95). Candidate replaces the DINO supplier with the fixed R5 PCA supplier:',
             '`max(same normalized native-CNN quarter map, quarter(R5 normalized four-block PCA mean map))`.',
             'Both use quarter/native reconstruction from the original pipeline. No new training, threshold, layer, PCA rank or fusion-weight search.',
             'The PCA supplier has different normal-bank sampling and context from the old DINO supplier; this tests the whole map replacement.',
             'No binary masks are generated, and production v6 is unchanged.', '',
             'Protocol `bde6ab2` requires both R3 controls to replay before any candidate PCA map access. Per-category all-image AU-PRO tolerance is 0.002.',
             'The first replay worker stopped on an incorrect import path before control scoring or candidate access.',
             'Import-only execution revision `75d9e07` calls the unchanged function from `inspector.models.base`, matching R3.',
             'The original numerical payload/directory are retained; old and new worker hashes, failure receipt and held reservations are archived.', '',
             'The original local LR2 feature/component directories named by the v6 export receipt are absent on this machine.',
             'Historical LR2 means below are context only. Passing this pilot cannot establish a reproduced v6 or leaderboard improvement.', '']
    if replayed:
        summary['replay_passed'] = replayed['passed']
        lines += ['## Control replay', '', '| Category | Original R3 AU-PRO | Replayed | Absolute error | Pass |', '|---|---:|---:|---:|---|']
        for cat, r in replayed['categories'].items():
            lines.append(f"| {cat} | {r['original_r3_aupro']:.8f} | {r['aupro_005']['all']:.8f} | {r['replay_absolute_error']:.3g} | {r['passed']} |")
        lines += ['', 'Raw CNN banks, per-image checkpoints and bundle values are checked; DINO import hashes, original normal P95, image IDs and GT hashes must match.', '']
    if result:
        verdict = decision(result, cfg)
        summary['decision'] = verdict
        lines += [f"Registered fixed-fusion pilot verdict: **{'PASS' if verdict['passes_fusion_pilot'] else 'FAIL'}**.", '',
                  '| Category | CNN+DINO control | CNN+PCA candidate | Delta | Historical LR2 context |', '|---|---:|---:|---:|---:|']
        for cat, r in result['categories'].items():
            lines.append(f"| {cat} | {r['control']['all']:.5f} | {r['candidate']['all']:.5f} | {r['candidate']['all'] - r['control']['all']:+.5f} | {r['historical_lr2_context']['hybrid']['all']:.5f} |")
        lines += ['', '| Subset | Control macro | Candidate macro | Delta |', '|---|---:|---:|---:|']
        for s, m in verdict['means'].items():
            lines.append(f"| {s} | {m['control']:.5f} | {m['candidate']:.5f} | {verdict['macro_deltas'][s]:+.5f} |")
        lines += ['', '| Safeguard | Pass |', '|---|---|'] + [f'| {k} | {v} |' for k, v in verdict['checks'].items()]
        lines += ['', 'AU-PRO@0.05 is computed on saved float32 quarter maps reconstructed to native pixels, with 2M negative sampling budget and 512 thresholds.',
                  'Regular/shift are paired on identical IDs and capture order. These are reused public data, two categories and one fixed policy, not independent confirmation.',
                  'A pass requires eight-category confirmation and a genuine LR2/v6 map comparison; a fail stops this max-fusion recipe without selecting another weight from public results.', '']
        if not verdict['passes_fusion_pilot']:
            lines += ['Retain the CNN+DINO supplier. This replacement removes old DINO information while adding PCA, so the regression alone',
                      'cannot identify PCA calibration as the sole cause. A CNN-alone and source-dominance diagnostic should precede new fusion weights.',
                      'Any learned fusion needs original-separated/cross-fitted normal and synthetic inputs, plus full-frame normal calibration.', '']
    elif status.get('phase') == 'stopped_replay_gate':
        lines += ['Replay failed, so no candidate maps were accessed or scored. This is an operational gate stop, not evidence of candidate accuracy.', '']
    if status.get('error'):
        lines += [f"Operational error: `{status['error']}`.", '']
    lines += ['## Resources', '', f"Cap **{cfg['budget_usd']:.2f} USD**; held reservations **{summary['reserved_usd']:.4f} USD**.",
              f"Measured completed CPU-worker compute **{measured['completed']:.4f} USD**, failed CPU-worker compute **{measured['failed']:.4f} USD**.",
              'Failed reservations remain held. Active estimates exclude controller/startup/build/storage/egress and are not invoices.',
              'No GPU call, new private submission or production edit was made by this experiment. Historical rice reproduction remains failed.', '']
    snapshot = read(ROOT / 'final-billing-and-apps.json')
    if snapshot:
        summary['final_active_tasks'] = sum(int(a['tasks']) for a in snapshot['apps'])
        summary['workspace_gross_metered_usd'] = float(snapshot['billing']['metered_cost'])
        lines += [f"Final pilot tasks **{summary['final_active_tasks']}**, workspace gross **{summary['workspace_gross_metered_usd']:.4f} USD** (lagging SDK meter).", '']
    audit = read(ROOT / 'artifact-audit.json')
    if audit:
        summary['artifact_audit_status'] = audit['status']
        lines += [f"Local source/revision/identity consistency audit: **{audit['status']}**; private map SHA checks run in the CPU workers.", '']
    validation = read(ROOT / 'local-validation.json')
    if validation:
        summary['local_validation'] = validation
        lines += [f"Local targeted checks: **{validation['checks_passed']} passed**, Ruff: **{validation['ruff']}**.", '']
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path('reports/26-pca-native-cnn-fusion.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
