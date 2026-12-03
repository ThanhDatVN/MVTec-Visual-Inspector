"""Prospective PCA map gates; no mask selection or leaderboard extrapolation."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path('reports/studies/modal/subspace-map-pilot')


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


def decision(result, cfg):
    rows = result['categories']
    complete = set(rows) == set(cfg['categories'])
    if not complete:
        return {'passes_matched_map_pilot': False, 'checks': {'all_categories': False}}
    means = {s: {m: sum(r['aupro_005'][m][s] for r in rows.values()) / len(rows) for m in ('knn', 'pca')} for s in ('all', 'regular', 'shift')}
    delta = {s: v['pca'] - v['knn'] for s, v in means.items()}
    per_category = {c: r['aupro_005']['pca']['all'] - r['aupro_005']['knn']['all'] for c, r in rows.items()}
    rules = cfg['decision']
    checks = {'all_categories': complete, 'macro_aupro': delta['all'] >= rules['macro_aupro_delta_min'],
              'worst_category': min(per_category.values()) >= rules['worst_category_aupro_delta_min'],
              'regular_shift': min(delta[s] for s in ('regular', 'shift')) >= rules['regular_shift_macro_delta_min']}
    return {'means': means, 'macro_deltas': delta, 'per_category_deltas': per_category,
            'checks': checks, 'passes_matched_map_pilot': all(checks.values())}


def main():
    launch, status, result = (read(ROOT / p) for p in ('launch.json', 'status.json', 'result.json'))
    cfg = launch['contract']
    ledger = Path('artifacts/modal/subspace-map-pilot/ledger.jsonl')
    reservations = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
    attempts = [read(p) for p in (ROOT / 'attempts').glob('*.json')]
    attempt_ids = {p.stem for p in (ROOT / 'attempts').glob('*.json')}
    summary = {'status': status, 'budget_usd': cfg['budget_usd'], 'reserved_usd': sum(r['reserved_usd'] for r in reservations),
               'active_compute_usd': {s: sum(r['seconds'] * r['hourly_usd'] / 3600 for r in attempts if r['status'] == s) for s in ('completed', 'failed')},
               'unreceipted_worker_reservations': [r for r in reservations if not r['action'].startswith('controller-') and r['action'] not in attempt_ids],
               'production_promotion': False, 'historical_rice_gate': 'failed', 'top100_rank_established': False,
               'protocol_implementation_commit': 'c907a28'}
    (ROOT / 'budget-ledger.json').write_text(json.dumps(reservations, indent=2), encoding='utf-8')
    lines = ['# Matched PCA and KNN anomaly map pilot', '',
             '2026-12-03, Asia/Saigon. Three reused public development categories; no new private evaluation.', '',
             f"Execution: **{status['status']}**, phase `{status.get('phase', '')}`.", '',
             '## Frozen comparison', '',
             'Protocol and worker were committed as `c907a28` before PCA public feature extraction.',
             'Frozen DINOv3 H+ blocks 7/15/23/31; same 48 bank-only normal originals and same density-selected 10,000 full-dimensional vectors per block.',
             'KNN retains the original centered-fp16/fp32 nearest-distance arithmetic. PCA fits mean/covariance/eigenvectors in float64,',
             'keeps the smallest rank explaining at least 99% normal variance, and scores explicit squared reconstruction residuals in float64.',
             'Each branch divides per-block native scores by its own true-validation-normal P95, then averages four blocks.',
             'Tiles use native 1024 / DINO640 / overlap256, bilinear native reconstruction and central ownership.',
             'No smoothing, morphology, binary masks or operating thresholds are added. Continuous maps are stored and scored as float32.', '',
             'Normal-only gates check PCA orthonormality, a known orthogonal perturbation score, discarded variance versus explicit residual energy,',
             'KNN replay and <=20 GiB allocated VRAM before public. Normal scales are committed before opening public features.',
             'Public input and ground-truth checksums are checked against the previously frozen manifests; GPU inference does not consume ground truth.', '',
             'This is an independently implemented mathematical adaptation of [SubspaceAD](https://arxiv.org/abs/2602.23013v3).',
             'The [RIIPS reference](https://github.com/riips/VAND4.0_IndustrialTrack_Regular) uses native DINOv3 7B, the last two blocks and all collected normal tokens.',
             'The H+ model, four blocks, tiled context and density-selected fit distribution here differ from that submission.',
             'No performance claim from the 7B method is transferred to this adaptation.', '']
    if status.get('error'):
        lines += [f"Operational error: `{status['error']}`. An incomplete execution has no accuracy verdict.", '']
    if result:
        verdict = decision(result, cfg)
        summary['decision'] = verdict
        anchor_mean = {s: sum(r['anchor_context'][s]['aupro_005'] for r in result['categories'].values()) / len(result['categories'])
                       for s in ('all', 'regular', 'shift')}
        summary['m02_fused_full_bank_context_macro'] = anchor_mean
        lines += [f"Matched map-pilot verdict: **{'PASS' if verdict['passes_matched_map_pilot'] else 'FAIL'}**.", '',
                  '| Category | KNN AU-PRO | PCA AU-PRO | Delta | M02 fused full-bank context |', '|---|---:|---:|---:|---:|']
        for cat, row in result['categories'].items():
            a, b = row['aupro_005']['knn']['all'], row['aupro_005']['pca']['all']
            lines.append(f"| {cat} | {a:.5f} | {b:.5f} | {b - a:+.5f} | {row['anchor_context']['all']['aupro_005']:.5f} |")
        lines += ['', '| Subset | KNN macro | PCA macro | Delta |', '|---|---:|---:|---:|']
        for subset, means in verdict['means'].items():
            lines.append(f"| {subset} | {means['knn']:.5f} | {means['pca']:.5f} | {verdict['macro_deltas'][subset]:+.5f} |")
        lines += ['', '| Registered safeguard | Pass |', '|---|---|'] + [f'| {k} | {v} |' for k, v in verdict['checks'].items()]
        lines += ['', 'Primary AU-PRO@0.05 uses the existing 2-million-negative sampling budget and 512-threshold evaluator.',
                  'These are point safeguards on development data, one seed; no uncertainty interval or independent confirmation is claimed.',
                  'M02 context includes a different full-bank WRN-fused branch and float16 stored maps. It is not the matched control or true LR2/v6.', '',
                  '| Category | PCA ranks by block | Peak allocated GiB | Maximum KNN replay RMS |', '|---|---|---:|---:|']
        for cat, row in result['categories'].items():
            p = row['profile']
            lines.append(f"| {cat} | {', '.join(str(x['rank']) for x in p['pca_profile'])} | {p['peak_vram_gib']:.3f} | {max(p['knn_replay_rms']):.6g} |")
        lines += ['', 'A positive result requires a genuine frozen LR2/v6 map comparison and eight-category confirmation before any production proposal.',
                  'A failed result stops this fixed EV=0.99 recipe; no rank, layer or fusion sweep is selected from these public results.', '']
        lines += [f"M02 fused full-bank three-category macro context: **{anchor_mean['all']:.5f}**, versus PCA **{verdict['means']['all']['pca']:.5f}**.",
                  'A gain over the matched, subset-bank DINO control must not be described as a gain over this stronger fused context or v6.', '']
    else:
        lines += ['No complete three-category map result is available yet.', '']
    lines += ['## Resources', '',
              f"Registered cap **{cfg['budget_usd']:.2f} USD**; retained reservations **{summary['reserved_usd']:.4f} USD**.",
              f"Measured completed worker compute **{summary['active_compute_usd']['completed']:.4f} USD**, failed worker compute **{summary['active_compute_usd']['failed']:.4f} USD**.",
              'Active estimates exclude startup/build/storage/egress/controller and preempted work lacking a terminal timing receipt; they are not invoices.',
              'Failed and unreceipted reservations remain held. Source, fitted PCA, normalizers and paired maps retain SHA receipts in the private results volume.',
              'Production v6 and src/ are unchanged. The historical rice gate remains failed. This pilot establishes no private top-100 rank.', '']
    billing = read(ROOT / 'final-billing-and-apps.json')
    probe = read(ROOT / 'can-artifact-probe.json')
    if probe:
        summary['can_artifact_probe'] = {k: probe[k] for k in ('checkpoints_checked', 'original_objects', 'all_selected_checkpoints_and_gt_sha_verified')}
        lines += [f"Post-result can artifact probe: **{probe['checkpoints_checked']} captures from {probe['original_objects']} original objects**, SHA and native shape checks passed.",
                  'Both maps are finite, nonconstant float32. In the two anomalous captures of one object, every positive pixel scores below',
                  'the per-image negative P95; this supports a real low-FPR detection failure in those captures, rather than empty map output.',
                  'This small diagnostic is not independent detector accuracy or an operating-point selection.', '']
    if billing:
        summary['final_active_tasks'] = sum(int(a['tasks']) for a in billing['apps'])
        summary['workspace_gross_metered_usd'] = float(billing['billing']['metered_cost'])
        lines += [f"Final snapshot: **{summary['final_active_tasks']} active pilot tasks**, workspace gross **{summary['workspace_gross_metered_usd']:.4f} USD** (lagging SDK meter, including other activity).", '']
    audit = read(ROOT / 'artifact-audit.json')
    if audit:
        summary['artifact_audit_status'] = audit['status']
        lines += [f"Local source/provenance/numerical-receipt consistency audit: **{audit['status']}**.",
                  'Binary PCA artifacts remain private; saved public map SHA values are verified by the CPU evaluator.', '']
    validation = read(ROOT / 'local-validation.json')
    if validation:
        summary['local_validation'] = validation
        lines += [f"Local targeted checks: **{validation['checks_passed']} passed**, Ruff: **{validation['ruff']}**.", '']
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path('reports/25-subspace-map-pilot.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
