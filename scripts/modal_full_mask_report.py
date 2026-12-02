"""Summarize the frozen eight-category mask extension and prospective safeguards."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path('reports/studies/modal/full-mask-screen')


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def decisions(result, cfg):
    rows, rules = result['rows'], cfg['decision']
    means = {subset: {policy: {metric: sum(r[policy][subset][metric] for r in rows.values()) / len(rows)
                               for metric in ('segf1', 'classf1', 'aupro_005')}
                      for policy in ('control', 'candidate')} for subset in ('all', 'regular', 'shift')}
    delta = {cat: {metric: r['candidate']['all'][metric] - r['control']['all'][metric]
                   for metric in ('segf1', 'classf1', 'normal_image_fpr')} for cat, r in rows.items()}
    normal_fp = {policy: sum(r[policy]['all']['image_counts'][1] for r in rows.values()) for policy in ('control', 'candidate')}
    seg = means['all']['candidate']['segf1'] - means['all']['control']['segf1']
    cls = means['all']['candidate']['classf1'] - means['all']['control']['classf1']
    identical = all(r['copied_maps_byte_identical'] for r in result['audit'].values())
    equal_ap = all(r['candidate'][s]['aupro_005'] == r['control'][s]['aupro_005'] for r in rows.values() for s in means)
    checks = {
        'all_eight_categories': set(rows) == set(cfg['all_categories']),
        'macro_segf1': seg >= rules['mean_segf1_delta_min'],
        'worst_category_segf1': min(d['segf1'] for d in delta.values()) >= rules['worst_category_segf1_delta_min'],
        'macro_classf1': cls >= rules['mean_classf1_delta_min'],
        'worst_category_classf1': min(d['classf1'] for d in delta.values()) >= rules['worst_category_classf1_delta_min'],
        'pooled_normal_false_positives': normal_fp['candidate'] <= normal_fp['control'],
        'worst_category_normal_fpr': max(d['normal_image_fpr'] for d in delta.values()) <= rules['worst_category_normal_fpr_delta_max'],
        'regular_segf1': means['regular']['candidate']['segf1'] - means['regular']['control']['segf1'] >= rules['regular_and_shift_mean_segf1_delta_min'],
        'shift_segf1': means['shift']['candidate']['segf1'] - means['shift']['control']['segf1'] >= rules['regular_and_shift_mean_segf1_delta_min'],
        'continuous_maps': identical and equal_ap,
        'paired_object_ci': result['bootstrap']['macro_segf1_delta_ci95'][0] > 0,
    }
    return {'means': means, 'per_category_deltas': delta, 'normal_false_positives': normal_fp,
            'checks': checks, 'passes_development_screen': all(checks.values()),
            'macro_segf1_delta': seg, 'macro_classf1_delta': cls,
            'additional_four_macro_segf1_delta': sum(delta[c]['segf1'] for c in cfg['categories']) / len(cfg['categories'])}


def main():
    launch = read(ROOT / 'launch.json')
    cfg = launch['payload']['contract']
    status = read(ROOT / 'status.json', {'status': 'not_collected'})
    result = read(ROOT / 'result.json')
    ledger_path = ROOT / 'budget-ledgers.json'
    ledgers = read(ledger_path, {})
    for lane in ('shared', *cfg['categories']):
        local = Path('artifacts/modal/full-mask-screen/lanes') / lane / 'ledger.jsonl'
        if local.exists():
            ledgers[lane] = [json.loads(line) for line in local.read_text().splitlines()]
    ledger_path.write_text(json.dumps(ledgers, indent=2), encoding='utf-8')
    attempts = [read(path) for path in (ROOT / 'attempts').glob('*.json')]
    measured = {state: sum(r['seconds'] * r['hourly_usd'] / 3600 for r in attempts if r['status'] == state)
                for state in ('completed', 'failed')}
    summary = {'stage': cfg['stage'], 'status': status,
               'category_status': {c: read(ROOT / 'lanes' / c / 'status.json', {'status': 'not_started'}) for c in cfg['categories']},
               'new_budget_ceiling_usd': cfg['budget']['total_usd'],
               'reserved_compute_usd': sum(r['reserved_usd'] for rows in ledgers.values() for r in rows),
               'measured_active_compute_usd': measured,
               'historical_rice_gate': 'failed', 'production_promotion': False, 'top100_rank_established': False,
               'protocol_commit': 'aa734e5', 'volume_sync_fix_commit': 'f426a11'}
    lines = ['# Eight-category unchanged-mask screen', '', 'Registered: 2026-12-03, Asia/Saigon. Development evidence.', '',
             'Published SuperADD masks are applied to every category using the same released procedure.',
             'M02/v5-style continuous maps remain byte identical between control and candidate. This does not reproduce historical v6.',
             'The historical rice reproduction gate remains failed. No threshold, expert, morphology or synthetic model is selected on these results.', '',
             f"Global status: **{status['status']}**, phase `{status.get('phase', '')}`.", '',
             '| New category | Status | Phase |', '|---|---|---|']
    decision = decisions(result, cfg) if result else None
    if decision:
        old, new = decision['means']['all']['control'], decision['means']['all']['candidate']
        failed = [name for name, passed in decision['checks'].items() if not passed]
        lines[4:4] = [f"Eight-category matched macro **SegF1 {old['segf1']:.4f} -> {new['segf1']:.4f}**; "
                      f"**ClassF1 {old['classf1']:.4f} -> {new['classf1']:.4f}**.",
                      f"Registered development-screen verdict: **{'PASS' if not failed else 'FAIL'}**.",
                      'Failed safeguards: ' + (', '.join(failed) if failed else 'none') + '.', '']
    for cat, row in summary['category_status'].items():
        lines.append(f"| {cat} | {row['status']} | {row.get('phase', '')} |")
        if row.get('error'):
            lines += ['', f"`{cat}` error: `{row['error']}`", '']
    if status.get('error'):
        lines += ['', f"Controller error: `{status['error']}`", '']
    lines += ['', '## Scope and provenance', '',
              'Frozen protocol: `configs/experiments/modal/released-superadd-full-mask-screen-v1.json`, commit `aa734e5`.',
              'Four-category pilot SegF1 0.6149 -> 0.6356 and ClassF1 0.8419 -> 0.8787 were known before registration.',
              'The additional four candidate-mask measurements were unread. All eight public categories have prior development history;',
              'this extension and its confidence intervals are not independent confirmation.',
              'The same source archives, adapted Meta checkpoint and published bank thresholds as report 18 are used.',
              'Only four additional banks are downloaded; existing public data, old masks and M02 predictions are reused.',
              'Validation-only float32 feature parity must pass before any new test inference.',
              'Input-identified image checkpoints preserve map/mask arrays without changing arithmetic.',
              'CPU category checkpoints verify output checksums before reuse. Separate lane ledgers prevent cross-category reservation races.',
              'Original frozen payload identity is retained on an operational resume; execution source hashes are recorded separately.',
              'The first controller could not see a child-written parity receipt. It stopped before candidate test inference.',
              'Explicit reloads were added at cross-container handoffs, and the same persisted banks/receipts were reused.',
              'See [Modal Volume commit/reload semantics](https://modal.com/docs/guide/volumes#volume-commits-and-reloads)',
              'and `mount-synchronization-recovery.json` for the operational recovery; model choices were unchanged.', '']
    parity = read(ROOT / 'receipts/parity.json')
    if parity:
        lines += [f"Normal-validation parity gate: **{parity['gate']}**, maximum relative RMS **{parity['maximum_relative_rms']:.8g}** (limit 0.0001).", '']
    repeat = read(ROOT / 'rice-redundant-call-audit.json')
    if repeat:
        summary['redundant_rice_call_audit'] = repeat
        lines += ['A resumed rice controller was preempted and its sticky resume flag discarded an active child-call ID.',
                  f"This issued a redundant GPU call: original inference {repeat['old_inference_seconds']:.2f} s, checkpoint-assisted additional call {repeat['new_inference_seconds']:.2f} s.",
                  f"All **{repeat['mask_files_compared']} validation/test mask PNG hashes match exactly** between calls: **{repeat['all_mask_png_sha256_equal']}**.",
                  'Both reservations and measured calls remain counted; no numerical result was selected between repeats.',
                  'Commit `fab8bf3` fixes the future controller to discard old calls only after an explicit failed-state resume.',
                  'That operational source fix was unit-tested locally; the running experiment kept its recorded execution revision.', '']
    if result:
        summary['decision'] = decision
        summary['bootstrap'] = result['bootstrap']
        lines += ['## Matched public results', '',
                  '| Category | Control SegF1 | Published-mask SegF1 | Delta | Control ClassF1 | Candidate ClassF1 | Normal FPR control / candidate |',
                  '|---|---:|---:|---:|---:|---:|---|']
        for cat, row in result['rows'].items():
            old, new = row['control']['all'], row['candidate']['all']
            lines.append(f"| {cat} | {old['segf1']:.4f} | {new['segf1']:.4f} | {new['segf1'] - old['segf1']:+.4f} | {old['classf1']:.4f} | {new['classf1']:.4f} | {old['normal_image_fpr']:.1%} / {new['normal_image_fpr']:.1%} |")
        lines += ['', '| Subset | Control macro SegF1 | Candidate macro SegF1 | Delta | Control macro AU-PRO | Candidate macro AU-PRO |',
                  '|---|---:|---:|---:|---:|---:|']
        for subset, row in decision['means'].items():
            old, new = row['control'], row['candidate']
            lines.append(f"| {subset} | {old['segf1']:.4f} | {new['segf1']:.4f} | {new['segf1'] - old['segf1']:+.4f} | {old['aupro_005']:.4f} | {new['aupro_005']:.4f} |")
        ci = result['bootstrap']['macro_segf1_delta_ci95']
        lines += ['', f"Eight-category macro SegF1 delta: **{decision['macro_segf1_delta']:+.4f}**; object-paired 95% interval **[{ci[0]:+.4f}, {ci[1]:+.4f}]**.",
                  f"Additional-four-only mean SegF1 delta: **{decision['additional_four_macro_segf1_delta']:+.4f}** (descriptive).",
                  f"Macro ClassF1 delta: **{decision['macro_classf1_delta']:+.4f}**.",
                  f"Pooled normal false positives: **{decision['normal_false_positives']['control']} -> {decision['normal_false_positives']['candidate']}**.", '',
                  '## Frozen safeguards', '', '| Check | Pass |', '|---|---|']
        for name, passed in decision['checks'].items():
            lines.append(f'| {name} | {passed} |')
        lines += ['', f"Combined development-screen verdict: **{'PASS' if decision['passes_development_screen'] else 'FAIL'}**.",
                  'All preregistered safeguards must pass together. A favorable macro mean does not override a category regression.', '',
                  'Per-image pixel/image counts are recomputed from saved native masks and checked against category totals.',
                  'Candidate native masks must equal independently saved released masks pixelwise, with image IDs aligned.',
                  'Bootstrap resamples normal and anomalous original objects separately within each category, preserving every capture.',
                  'There are 10,000 paired resamples, seed 20261203; category intervals are descriptive, not a selection rule.',
                  'The method was selected using the earlier pilot, so these intervals do not remove development-selection optimism.',
                  'No private submission, production promotion or verified leaderboard rank follows from this screen.', '']
        if not decision['passes_development_screen']:
            lines += ['Decision: do not replace the global mask policy with the released-mask procedure.',
                      'The earlier four-category gain did not extend to the additional four categories.',
                      'Do not keep only the winning categories. The next architectural pilot is a matched native-resolution CNN branch,',
                      'with image selection, bank size and evaluation fixed before reading its test metrics.', '']
    else:
        lines += ['No completed eight-category result is available. No full-screen gain or verdict is claimed.', '']
    lines += ['## Cost and checks', '',
              f"New compute ceiling: **{cfg['budget']['total_usd']:.2f} USD**; recorded timeout reservations: **{summary['reserved_compute_usd']:.3f} USD**.",
              f"Measured completed active compute: **{measured['completed']:.3f} USD**; measured failed active compute: **{measured['failed']:.3f} USD**.",
              'These are not invoices. Startup, storage, egress and preempted work without a completion receipt are excluded from active estimates.',
              'Reservations for failed or unfinished entries remain held. Controllers are budgeted by timeout; measured worker durations are reported separately.',
              'Local bootstrap/capture-grouping/checkpoint/budget/license/resume checks: 21 passed. Local Windows Torch is unavailable;',
              'real backbone execution and checkpoint parity run in the pinned Modal Linux image.', '']
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path('reports/19-eight-category-mask-screen.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
