"""Report completed trained residual pilots against both registered controls."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path('reports/studies/modal/vector-residual-fit')
SUBSETS = ('all', 'regular', 'shift')


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


def decisions(result, cfg):
    rows = result['categories']
    evaluated = {c: r for c, r in rows.items() if r['status'] == 'evaluated'}
    complete = set(rows) == set(cfg['categories']) and set(evaluated) == set(cfg['categories'])
    checks = {'all_three_paired_public_evaluations': complete,
              'all_normal_synthetic_calibrations': result['all_calibration_passed']}
    if not complete:
        return {'passes_development_pilot': False, 'checks': checks,
                'public_categories': sorted(evaluated), 'missing_public_categories': sorted(set(cfg['categories']) - set(evaluated))}
    means = {s: {a: {m: sum((r['anchor'] if a == 'm02' else r['rows'][a])[s][m] for r in rows.values()) / len(rows)
                     for m in ('segf1', 'classf1', 'normal_image_fpr')}
                 for a in ('scalar', 'vector', 'm02')} for s in SUBSETS}
    rules = cfg['decision']
    comparisons = {}
    for control in ('scalar', 'm02'):
        delta = {s: {m: means[s]['vector'][m] - means[s][control][m] for m in means[s]['vector']} for s in SUBSETS}
        category_delta = {c: {m: r['rows']['vector']['all'][m] - (r['anchor'] if control == 'm02' else r['rows'][control])['all'][m]
                              for m in ('segf1', 'classf1', 'normal_image_fpr')} for c, r in rows.items()}
        comparisons[control] = {'macro_deltas': delta, 'per_category_deltas': category_delta}
        checks.update({control + '/macro_segf1': delta['all']['segf1'] >= rules['macro_segf1_gain_vs_scalar_and_m02_min'],
                       control + '/worst_category': min(r['segf1'] for r in category_delta.values()) >= rules['worst_category_segf1_delta_min'],
                       control + '/macro_classf1': delta['all']['classf1'] >= rules['macro_classf1_delta_min'],
                       control + '/normal_fpr': max(r['normal_image_fpr'] for r in category_delta.values()) <= rules['normal_image_fpr_increase_max'],
                       control + '/regular_shift': min(delta[s]['segf1'] for s in ('regular', 'shift')) >= rules['regular_and_shift_macro_segf1_delta_min']})
    return {'means': means, 'comparisons': comparisons, 'checks': checks,
            'passes_development_pilot': all(checks.values())}


def main():
    launch, status, result = (read(ROOT / name) for name in ('launch.json', 'status.json', 'result.json'))
    cfg = launch['payload']['contract']
    ledger = Path('artifacts/modal/vector-residual-fit/ledger.jsonl')
    reservations = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    (ROOT / 'budget-ledger.json').write_text(json.dumps(reservations, indent=2), encoding='utf-8')
    attempts = [read(p) for p in (ROOT / 'attempts').glob('*.json')]
    attempt_ids = {p.stem for p in (ROOT / 'attempts').glob('*.json')}
    unreceipted = [r for r in reservations if not r['action'].startswith('controller-') and r['action'] not in attempt_ids]
    measured = {s: sum(r['seconds'] * r['hourly_usd'] / 3600 for r in attempts if r['status'] == s) for s in ('completed', 'failed')}
    summary = {'status': status, 'budget_usd': cfg['budget_usd'], 'parent_vector_cap_usd': cfg['parent_vector_cap_usd'],
               'reserved_usd': sum(r['reserved_usd'] for r in reservations), 'measured_active_compute_usd': measured,
               'worker_reservations_without_terminal_timing_receipt': unreceipted,
               'production_promotion': False, 'historical_rice_gate': 'failed', 'top100_rank_established': False,
               'protocol_commit': '83cf6f6', 'implementation_commit': '0a11158'}
    lines = ['# Trained scalar and vector residual pilot', '',
             '2026-12-03, Asia/Saigon. Can, sheet_metal and wallplugs; one seed; reused public development categories.', '',
             f"Execution status: **{status['status']}**, phase `{status.get('phase', '')}`.", '',
             '## Fixed experiment', '',
             'DINOv3 H+ blocks 7/15/23/31; 10,000 reference vectors per block, matching in all 1,280 dimensions.',
             'For each category, 96 original training normals are partitioned into bank 48 / head train 32 / head holdout 16.',
             'All derivatives remain with their original. No head-training original or descendant appears in the reference bank.',
             'Each head uses the same crop, record order, common-layer initialization, WRN/RGB detail features and optimizer schedule.',
             'The scalar branch receives L2 distance and cosine; the vector branch receives 1,280 absolute residual channels and cosine.',
             'The decoder has 252,673 scalar versus 580,097 vector parameters. This comparison changes both representation and parameter count;',
             'a positive result would require a capacity control before attributing the gain solely to residual information.', '',
             '1,000 AdamW steps per head, batch 1, learning rate 0.001, weighted BCE plus soft Dice.',
             'Stable-v2 synthetic defects are used in optimizer updates. Ring defects are excluded from optimizer updates but used for',
             'checkpoint selection and calibration; ring performance is therefore a selection diagnostic rather than an untouched family test.',
             'Checkpoint loss is evaluated every 100 steps on 8 of the 16 held-out originals. Channel statistics use only the 32 training originals.', '',
             'Native tiles are 1,024 pixels, DINO input 640 pixels, head output 512 pixels, followed by bilinear native probability reconstruction.',
             'Full-frame inference uses the same native tile context with central ownership.',
             'A fixed threshold grid 0.05..0.95 must meet empirical normal image FPR <=0.10 and pixel FPR <=0.001, including gain derivatives.',
             'Choose the best worst-family synthetic F1 among feasible thresholds; require that F1 >=0.10 for both heads.',
             'A category failing calibration stops before public feature access. Gates are never relaxed after observing results.', '',
             'Protocol `83cf6f6`; worker implementation `0a11158`. Exact source hashes, partitions, manifests and checkpoint pins are in `launch.json`.',
             'The M02 full-bank anchor is a separately identified historical mask receipt; this subset-bank pilot is not a v6/LR2 reproduction.', '',
             '## Training and calibration', '',
             '| Category | Head | Optimizer steps | Selected step | Holdout loss | Threshold | Worst-family F1 | Normal image / pixel FPR | Calibration |',
             '|---|---|---:|---:|---:|---:|---:|---|---|']
    for cat in cfg['categories']:
        fit = read(ROOT / f'{cat}-train.json')
        if not fit:
            lines.append(f'| {cat} | both | pending | | | | | | pending |')
            continue
        for name in ('scalar', 'vector'):
            c, b = fit['calibration'][name], fit['best'][name]
            fpr = f"{c['normal_image_fpr']:.4g} / {c['normal_pixel_fpr']:.4g}" if 'normal_image_fpr' in c else 'no feasible threshold'
            worst = f"{c['worst_family_f1']:.4f}" if 'worst_family_f1' in c else 'n/a'
            lines.append(f"| {cat} | {name} | {fit['optimizer_steps_per_head']} | {b['step']} | {b['loss']:.5f} | {c['threshold']} | {worst} | {fpr} | {c['reason']} |")
    lines += ['', 'Empirical FPR is measured on this small calibration set and does not establish a population-level false-alarm guarantee.', '']
    if Path('reports/figures/vector_residual_training.png').exists():
        lines += ['![Held-out loss and native calibration](figures/vector_residual_training.png)', '']
    if result:
        decision = decisions(result, cfg)
        summary['decision'] = decision
        lines += [f"Registered three-category pilot verdict: **{'PASS' if decision['passes_development_pilot'] else 'FAIL'}**.", '']
        if 'means' in decision:
            from modal_mask_statistics import paired_object_bootstrap

            summary['bootstrap'] = {c: paired_object_bootstrap(
                {cat: r['paired_vs_' + ('anchor' if c == 'm02' else 'scalar')] for cat, r in result['categories'].items()},
                resamples=cfg['decision']['bootstrap_resamples'], seed=cfg['decision']['bootstrap_seed']) for c in ('scalar', 'm02')}
            lines += ['| Category | Scalar SegF1 | Vector SegF1 | M02 SegF1 | Scalar / vector / M02 ClassF1 |',
                      '|---|---:|---:|---:|---|']
            for cat, row in result['categories'].items():
                a, b, old = row['rows']['scalar']['all'], row['rows']['vector']['all'], row['anchor']['all']
                lines.append(f"| {cat} | {a['segf1']:.5f} | {b['segf1']:.5f} | {old['segf1']:.5f} | {a['classf1']:.5f} / {b['classf1']:.5f} / {old['classf1']:.5f} |")
            lines += ['', '| Comparison | Macro SegF1 delta | Object-paired 95% interval | ClassF1 delta |', '|---|---:|---|---:|']
            for control, row in decision['comparisons'].items():
                ci = summary['bootstrap'][control]['macro_segf1_delta_ci95']
                d = row['macro_deltas']['all']
                lines.append(f"| Vector vs {control} | {d['segf1']:+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] | {d['classf1']:+.5f} |")
            lines += ['', 'Intervals resample normal/anomalous original objects within each category, keeping all captures together.',
                      'Primary mask metrics are reread from submitted native PNGs. Float16 learned probability AU-PRO is diagnostic.', '']
        else:
            lines += ['The complete paired public comparison was blocked by the registered calibration gate.',
                      'A failed family or infeasible threshold is a failed candidate, not a public accuracy estimate.', '']
        lines += ['| Safeguard | Pass |', '|---|---|'] + [f'| {k} | {v} |' for k, v in decision['checks'].items()]
    audit = read(ROOT / 'synthetic-visibility-audit.json')
    if audit:
        lines += ['', '## Synthetic label visibility', '',
                  f"Local normal-only diagnostic: NumPy {audit['numpy']}, OpenCV {audit['opencv']}; 384 generated crops, zero public images.",
                  'This reconstructs the registered generator on the same original normals; it does not alter the active training protocol.', '',
                  '| Category | Role / family | Unchanged labeled pixels | Labeled pixels with max RGB change <8 | Entirely invisible records |',
                  '|---|---|---:|---:|---:|']
        for cat, groups in audit['summary'].items():
            for key, row in groups.items():
                lines.append(f"| {cat} | {key} | {row['unchanged_mask_fraction']:.2%} | {row['low_contrast_lt8_mask_fraction']:.2%} | {row['entirely_invisible_records']} / {row['records']} |")
    coverage = read(ROOT / 'can/normal-coverage.json')
    if coverage:
        summary['can_normal_coverage'] = coverage['summary']
        lines += ['', '## Frozen can normal coverage diagnosis', '',
                  'Registered after the vector calibration failure as `c8cfbb9`; same weights, bank, normalization and probability thresholds.',
                  'Sixteen original-separated training normals are compared as selected cached crops and as complete native images.',
                  'Zero optimizer updates, zero public images, and no new operating point. Threshold 0.95 is only the highest registered diagnostic value.', '',
                  '| Head | Crop normal FP images / 16 | Full-frame normal FP images / 16 | Crop / full FP pixels | Selected-owner probability max error |',
                  '|---|---:|---:|---|---:|']
        for name, row in coverage['summary'].items():
            a, b = row['crop'], row['full']
            lines.append(f"| {name} | {a['false_positive_images_at_095']} | {b['false_positive_images_at_095']} | {a['false_positive_pixels_at_095']} / {b['false_positive_pixels_at_095']} | {row['owner_parity_max_abs_difference']:.6g} |")
        lines += ['', 'Owner parity compares the same output pixels from the same 1,024-pixel model context.',
                  'A larger full-frame false-alarm count can reveal unseen spatial coverage; remaining validation differences are not identified as lighting effects by this probe.', '']
        selected = read(ROOT / 'can-train.json')['calibration']['scalar']['threshold']
        index = coverage['thresholds'].index(selected)
        chosen = {mode: {'false_positive_images': sum(r['heads']['scalar'][mode + '_above'][index] > 0 for r in coverage['rows']),
                         'false_positive_pixels': sum(r['heads']['scalar'][mode + '_above'][index] for r in coverage['rows'])} for mode in ('crop', 'full')}
        summary['can_normal_probe_at_frozen_scalar_threshold'] = {'threshold': selected, **chosen}
        lines += [f"At the scalar head's actual frozen threshold **{selected:.2f}**, normal false-alarm captures are **{chosen['crop']['false_positive_images']}/16 crop -> {chosen['full']['false_positive_images']}/16 full-frame**.",
                  'This is the same 16 normal originals with added spatial coverage, not an independent accuracy test or a threshold retune.', '']
    lines += ['', '## Practical next experiments', '',
              '1. Prioritize normal spatial coverage when calibration fails: sample all native windows of each training normal while',
              '   retaining the original 40% normal/gain and 60% synthetic step mixture. Keep bank, channel statistics and head fixed',
              '   to isolate coverage; calibrate both controls on full-frame holdout and true-validation normals.',
              '   Audit generator labels against actual changed pixels and stratify weak/medium/strong contrast and thin defects.',
              '   Preserve weak-defect coverage rather than making every synthetic defect easy. Reserve an untouched third family.',
              '2. Test a constrained feature-space synthesis arm inspired by GLASS: frozen encoder, bounded gradient-ascent perturbations',
              '   around normal features, then a small discriminator. Pair it with image-space defects and compare to image synthesis alone.',
              '   This is a proposed adaptation, not a reproduced GLASS result or an established improvement on AD 2.',
              '   [Original paper](https://arxiv.org/abs/2407.09359), [author implementation](https://github.com/cqylunlun/GLASS).',
              '3. If the vector arm passes both controls, run a capacity-matched scalar ablation and then the frozen eight-category confirmation.',
              '   Otherwise stop this decoder recipe and use the full-dimensional released ISVL++ checkpoint as a separate reference.',
              '   [Author repository](https://github.com/ISVL119/isvl-plusplus).',
              '4. Preserve v6 while testing a continuous-map supplier separately from the mask decision; the earlier native CNN improved',
              '   continuous AU-PRO but failed SegF1, so map ranking alone cannot justify replacing masks.', '',
              '## Resources and verification', '',
              f"New training cap **{cfg['budget_usd']:.2f} USD**, within the **{cfg['parent_vector_cap_usd']:.2f} USD** vector envelope including the prior 0.80 USD smoke cap.",
              f"Held timeout reservations **{summary['reserved_usd']:.4f} USD**; measured completed active worker compute **{measured['completed']:.4f} USD**; failed active compute **{measured['failed']:.4f} USD**.",
              'These resource estimates exclude startup/build/storage/egress, controller and unrecorded preempted time; they are not invoices.',
              'Failed reservations remain held; gross SDK workspace metering can lag and includes other activity.',
              'Banks, residual caches, optimizer states, fitted weights and any native public PNGs remain in the private account-3 results volume.',
              'Source under src/, production recipes and v6 are unchanged. The historical rice gate remains failed.',
              'No private submission or verified top-100 leaderboard position is produced by this development pilot.', '']
    if result:
        lines += ['A separate future hypothesis is a calibration-driven expert router: choose a head only when its normal/synthetic gate passes,',
                  'then use a frozen fallback otherwise. Can favors scalar feasibility while wallplugs favors vector feasibility in this run.',
                  'Any such router needs a newly registered global selection rule and independent calibration checks; it is not a waiver of this failed paired pilot.', '']
    if unreceipted:
        lines += [f"**{len(unreceipted)} worker reservation(s)** have no terminal timing receipt; their full timeout reservations remain included.",
                  'This includes preempted work, which cannot be priced from completed-worker timings alone.', '']
    billing = read(ROOT / 'final-billing-and-apps.json')
    if billing:
        summary['final_active_pilot_tasks'] = sum(int(a['tasks']) for a in billing['apps'])
        summary['workspace_gross_metered_usd'] = float(billing['billing']['metered_cost'])
        lines += [f"Final snapshot: **{summary['final_active_pilot_tasks']} active pilot tasks**; workspace gross **{summary['workspace_gross_metered_usd']:.4f} USD**.", '']
    provenance = read(ROOT / 'artifact-audit.json')
    if provenance:
        summary['artifact_audit_status'] = provenance['status']
        lines += [f"Collected provenance/curve/count consistency audit: **{provenance['status']}**.",
                  'The audit checks registered source hashes, 224 record roles per category, 10k bank receipts, NN replay, fitted statistics IDs,',
                  'calibration reproduction and any per-image count totals. It does not download or independently rehash private binary model artifacts.', '']
    validation = read(ROOT / 'local-validation.json')
    if validation:
        summary['local_validation'] = validation
        lines += [f"Local targeted checks: **{validation['checks_passed']} passed**; Ruff: **{validation['ruff']}**.", '']
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path('reports/23-trained-vector-residual-pilot.md').write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
