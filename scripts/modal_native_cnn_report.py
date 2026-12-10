"""Report the registered paired-resolution pilot without selecting a new recipe."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path('reports/studies/modal/native-cnn-pilot')
MODES = ('resize1280', 'native')


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


def decisions(result, cfg):
    rows = result['categories']
    means = {subset: {mode: {metric: sum(r['rows'][mode]['primary_mask'][subset][metric] for r in rows.values()) / len(rows)
                             for metric in ('segf1', 'classf1')}
                     for mode in MODES} for subset in ('all', 'regular', 'shift')}
    ap = {mode: sum(r['rows'][mode]['metrics']['aupro_005'] for r in rows.values()) / len(rows) for mode in MODES}
    deltas = {cat: {metric: r['rows']['native']['primary_mask']['all'][metric] - r['rows']['resize1280']['primary_mask']['all'][metric]
                    for metric in ('segf1', 'classf1')} for cat, r in rows.items()}
    delta = {metric: means['all']['native'][metric] - means['all']['resize1280'][metric] for metric in ('segf1', 'classf1')}
    delta['aupro_005'] = ap['native'] - ap['resize1280']
    rules = cfg['decision']
    checks = {'registered_categories': set(rows) == set(cfg['categories']),
              'macro_segf1': delta['segf1'] >= rules['macro_segf1_delta_min'],
              'worst_category_segf1': min(r['segf1'] for r in deltas.values()) >= rules['worst_category_segf1_delta_min'],
              'macro_aupro': delta['aupro_005'] >= rules['macro_aupro_delta_min'],
              'macro_classf1': delta['classf1'] >= rules['macro_classf1_delta_min']}
    return {'means': means, 'macro_aupro_005': ap, 'macro_deltas': delta,
            'per_category_deltas': deltas, 'checks': checks,
            'passes_development_pilot': all(checks.values())}


def main():
    launch, status, result = (read(ROOT / name) for name in ('launch.json', 'status.json', 'result.json'))
    cfg = launch['payload']['contract']
    ledger = Path('artifacts/modal/native-cnn-pilot/ledger.jsonl')
    reservations = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    (ROOT / 'budget-ledger.json').write_text(json.dumps(reservations, indent=2), encoding='utf-8')
    attempts = [read(p) for p in (ROOT / 'attempts').glob('*.json')]
    measured = {state: sum(r['seconds'] * r['hourly_usd'] / 3600 for r in attempts if r['status'] == state)
                for state in ('completed', 'failed')}
    summary = {'status': status, 'registered_budget_usd': cfg['budget_usd'],
               'reserved_compute_usd': sum(r['reserved_usd'] for r in reservations),
               'measured_active_compute_usd': measured, 'production_promotion': False,
               'historical_rice_gate': 'failed', 'top100_rank_established': False,
               'protocol_commit': '570a4df', 'model_commit': '4030d90', 'path_fix_commit': '24f9b9e'}
    audit = read(ROOT / 'artifact-audit.json')
    summary['artifact_audit_status'] = audit['status'] if audit else 'not_collected'
    validation = read(ROOT / 'local-validation.json', {})
    summary['local_checks_passed'] = validation.get('local_checks_passed')
    lines = ['# Matched native-resolution CNN pilot', '',
             'Registered and measured: 2026-12-03, Asia/Saigon. Repeated-use public development data, one seed.', '',
             f"Status: **{status['status']}**, phase `{status.get('phase', '')}`.", '',
             '## Fixed comparison', '',
             'Workspace 3; sheet_metal and wallplugs. WRN50-2 ImageNet V1, layer2 only, 512-dimensional descriptors.',
             'The two arms use the same 64 hash-selected normal originals and 1,024 normalized-lattice positions per original.',
             'A seed-0 Gaussian projection to 128 dimensions is used only to select each 10,000-vector greedy coreset.',
             'Nearest-neighbor distances use all 512 dimensions in float32; stored descriptors and raw maps use float16.',
             'Full-frame resize1280 is compared with full-frame native input. Both banks are saved before test feature access.',
             'Both arms smooth at sigma 4 native pixels, normalize with normal-validation P95, and max-fuse with the same SHA-pinned current M02 DINO maps.',
             'The v5 mask policy is unchanged; the P95x1.3 threshold is fitted on normal validation only.',
             'This matched subset control differs from the historical full-bank WRN branch. Its comparison isolates resolution within this pilot;',
             'it does not reproduce v6. Full-bank M02 mask scores are shown separately as context.', '',
             'Protocol: `configs/experiments/modal/native-cnn-pilot-v1.json` (commit `570a4df`).',
             'Model/evaluation implementation was committed as `4030d90` before GPU execution.',
             'The first CPU evaluation stopped because a relative recipe path resolved under `/root`.',
             'Commit `24f9b9e` resolves the existing recipe under `/workspace`; it changes no model or arithmetic.',
             'The same directory, completed sheet_metal bank/prediction receipts and original reservations were retained.',
             'The failed attempt remains in `attempts/`; no pilot test metric had been returned before this fix.', '']
    if result:
        decision = decisions(result, cfg)
        summary.update(decision=decision, bootstrap=result['bootstrap'])
        old, new = (decision['means']['all'][m] for m in MODES)
        ap = decision['macro_aupro_005']
        lines[6:6] = [f"Paired macro **SegF1 {old['segf1']:.4f} -> {new['segf1']:.4f}**; **ClassF1 {old['classf1']:.4f} -> {new['classf1']:.4f}**; "
                       f"**AU-PRO@0.05 {ap['resize1280']:.4f} -> {ap['native']:.4f}**.",
                       f"Registered pilot verdict: **{'PASS' if decision['passes_development_pilot'] else 'FAIL'}**.", '']
        lines += ['## Public results', '',
                  '| Category | Resize SegF1 | Native SegF1 | Delta | Resize ClassF1 | Native ClassF1 | Resize / native AU-PRO | M02 full-bank SegF1 anchor |',
                  '|---|---:|---:|---:|---:|---:|---|---:|']
        for cat, row in result['categories'].items():
            a, b = (row['rows'][m] for m in MODES)
            am, bm = a['primary_mask']['all'], b['primary_mask']['all']
            lines.append(f"| {cat} | {am['segf1']:.4f} | {bm['segf1']:.4f} | {bm['segf1'] - am['segf1']:+.4f} | {am['classf1']:.4f} | {bm['classf1']:.4f} | {a['metrics']['aupro_005']:.4f} / {b['metrics']['aupro_005']:.4f} | {row['anchor']['all']['segf1']:.4f} |")
        anchor = {metric: sum(r['anchor']['all'][metric] for r in result['categories'].values()) / len(result['categories'])
                  for metric in ('segf1', 'classf1', 'aupro_005')}
        summary['m02_full_bank_context_only'] = anchor
        lines += ['', f"Context-only M02 full-bank two-category macro: SegF1 **{anchor['segf1']:.4f}**, ClassF1 **{anchor['classf1']:.4f}**, AU-PRO **{anchor['aupro_005']:.4f}**.",
                  'This uses the historical full WRN branch and full-mask-screen receipts; its AU-PRO uses reloaded float16 fused maps.',
                  'It is not the matched subset control or the LR2 continuous-map branch used by v6.', '']
        lines += ['', '| Subset | Resize macro SegF1 | Native macro SegF1 | Delta | Resize macro ClassF1 | Native macro ClassF1 |',
                  '|---|---:|---:|---:|---:|---:|']
        for subset, row in decision['means'].items():
            a, b = (row[m] for m in MODES)
            lines.append(f"| {subset} | {a['segf1']:.4f} | {b['segf1']:.4f} | {b['segf1'] - a['segf1']:+.4f} | {a['classf1']:.4f} | {b['classf1']:.4f} |")
        lines += ['', '| Category | Normal false positives resize / native | Normal images | Validation mask threshold resize / native |',
                  '|---|---|---:|---|']
        for cat, row in result['categories'].items():
            a, b = (row['rows'][m] for m in MODES)
            ac, bc = (r['primary_mask']['all']['image_counts'] for r in (a, b))
            lines.append(f"| {cat} | {ac[1]} / {bc[1]} | {ac[1] + ac[3]} | {a['calibration']['mask_threshold']:.6g} / {b['calibration']['mask_threshold']:.6g} |")
        wall = result['categories']['wallplugs']['rows']
        a, b = (wall[m]['primary_mask']['shift'] for m in MODES)
        lines += ['', f"wallplugs shift SegF1 falls **{a['segf1']:.4f} -> {b['segf1']:.4f}**: false-positive pixels **{a['pixel_counts'][1]:,} -> {b['pixel_counts'][1]:,}**, "
                  f"while false-negative pixels **{a['pixel_counts'][2]:,} -> {b['pixel_counts'][2]:,}**.",
                  'This suggests a transfer problem at the fixed normal-derived mask operating point under capture shift, despite improved continuous ranking.',
                  'It does not identify a validated replacement threshold.', '']
        ci = result['bootstrap']['macro_segf1_delta_ci95']
        lines += ['', f"Macro SegF1 delta **{decision['macro_deltas']['segf1']:+.4f}**, object-paired 95% interval **[{ci[0]:+.4f}, {ci[1]:+.4f}]**.",
                  '10,000 resamples, seed 20261203, normal/anomalous original objects sampled separately within category; all captures stay together.',
                  'These are descriptive development intervals. The registered two-category pilot uses point safeguards and does not require a positive interval.', '',
                  '## Registered safeguards', '', '| Check | Pass |', '|---|---|']
        lines += [f'| {name} | {passed} |' for name, passed in decision['checks'].items()]
        lines += ['', 'All safeguards must pass together. No category, mask threshold, encoder layer or fusion setting is selected after observing these results.',
                  'Primary SegF1 pools native pixel counts within category; primary ClassF1 uses nonempty submitted masks as rejection decisions.',
                  'AU-PRO is evaluated on continuous fused maps with the existing 512-threshold, 2-million-negative-sample evaluator.',
                  'All-image AU-PRO is reported; regular/shift rows above report primary mask metrics.',
                  'Native PNG masks and per-image paired counts are retained in the private results volume.',
                  'Saved fused NPZ maps are float16; primary masks and AU-PRO were computed before that final fused-map quantization.', '']
        if audit:
            checked = sum(r['native_masks_checked'] for r in audit['categories'].values())
            lines += [f"Independent local artifact audit: **{audit['status']}**, **{checked} native mask PNGs**.",
                      'Downloaded masks reproduce every per-image pixel/image count exactly on manifest-matched local public ground truth.',
                      'Both bank SHA-256 values, 10,000 unique coreset indices, bank shapes and matched normal IDs were also checked.', '']
        lines += ['## Normal-only geometry and bank audit', '',
                  '| Category | Normal probe peak GiB resize / native | Entire GPU stage seconds | Identical selected normal IDs | Bank shape in both arms |',
                  '|---|---|---:|---|---|']
        for cat in cfg['categories']:
            inference = read(ROOT / f'{cat}-inference.json')
            a, b = (inference['banks'][m] for m in MODES)
            seconds = sum(r['seconds'] for r in attempts if r['stage'] == cat + '-gpu')
            same = a['normal_ids'] == b['normal_ids']
            lines.append(f"| {cat} | {a['normal_profile_peak_vram_gib']:.3f} / {b['normal_profile_peak_vram_gib']:.3f} | {seconds:.2f} | {same} | {a['bank_size']} x {a['dimensions']} / {b['bank_size']} x {b['dimensions']} |")
        lines += ['', 'The 20 GiB gate is checked on the largest selected training/validation normal before test inference.',
                  'The recorded GPU stage duration includes both arms, bank construction, inference and checkpoint writes; it is not per-arm inference latency.', '',
                  'Decision: ' + ('the native branch passes this subset pilot; require broader full-bank development validation before a production proposal.'
                                  if decision['passes_development_pilot'] else
                                  'do not promote this native branch. It failed at least one frozen safeguard; retain the production recipe.'),
                  'Historical rice reproduction remains failed. No private submission or verified leaderboard rank is produced by this pilot.', '']
        if decision['macro_deltas']['aupro_005'] > 0 and not decision['passes_development_pilot']:
            lines += ['The continuous-map gain motivates a separate future map-supplier comparison against the frozen LR2/v6 continuous branch,',
                      'with the existing v6 masks held fixed. It is not evidence that this max-fused CNN map beats LR2.',
                      'A mask-calibration experiment should fit its rule on normal/synthetic holdout and lock it before public scoring.',
                      'Neither follow-up has been run here; changing the failed pilot after observing public metrics would be a new development experiment.', '']
    else:
        lines += ['No complete paired result is available; no accuracy verdict is claimed.', '']
    lines += ['## Resources and validation', '',
              f"Registered cap: **{cfg['budget_usd']:.2f} USD**; retained timeout reservations: **{summary['reserved_compute_usd']:.3f} USD**.",
              f"Measured completed active worker compute: **{measured['completed']:.3f} USD**; measured failed compute: **{measured['failed']:.3f} USD**.",
              'These are resource estimates, not invoices; image builds, startup, storage, egress, controllers and unrecorded preempted work are excluded from measured active worker compute.',
              'Failed timeout reservations stay held. Actual workspace gross metering and final task snapshots are saved separately.',
              f"Local geometry, safeguard, bootstrap, resume, budget, checkpoint and license checks: **{validation.get('local_checks_passed', 'not collected')} passed**, without importing local Torch.",
              'Real CNN execution runs on the pinned Modal Linux/PyTorch image. No source or production recipe under `src/` was changed.', '']
    billing = read(ROOT / 'final-workspace-billing.json')
    if billing:
        lines += [f"Final workspace-3 reported gross metering: **{float(billing['summary']['metered_cost']):.4f} USD**.",
                  'Gross workspace metering can lag and includes other activity in the billing period; credits/net charge are separate.', '']
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path('reports/20-native-cnn-pilot.md').write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
