"""Summarize the predeclared head pilots without treating a one-category result as confirmation."""

from __future__ import annotations

import json
from pathlib import Path


def main():
    root = Path('reports/studies/modal')
    rows, stages = {}, {}
    actual, reserved = 0., 0.
    mappings = {
        'head-cache-ledger.jsonl': {'prepare': 'head-pilot/cache-prepare.json', 'fold-0': 'head-pilot/cache-fold-0.json',
                                  'fold-1': 'head-pilot/cache-fold-1.json', 'full': 'head-pilot/cache-full.json'},
        'head-training-ledger.jsonl': {'head-training': 'head-pilot/result.json'},
        'head-training-cnn2-ledger.jsonl': {'head-training': 'head-pilot-cnn2/result.json'},
        'head-smoke-ledger.jsonl': {'runtime-smoke': 'head-pilot/runtime-smoke.json'},
        'head-hybrid-ledger.jsonl': {'hybrid-followup': 'head-hybrid/result.json'},
    }
    snapshot = root / 'head-budget-ledgers.json'
    ledgers = json.loads(snapshot.read_text()) if snapshot.exists() else {}
    for name, paths in mappings.items():
        ledger = Path('artifacts/modal') / name
        if ledger.exists():
            ledgers[name] = [json.loads(line) for line in ledger.read_text().splitlines()]
        if name not in ledgers:
            continue
        events = ledgers[name]
        reserved += sum(e['reserved_usd'] for e in events)
        for action, path in paths.items():
            matches = [e for e in events if e['action'] == action]
            if matches and (root / path).exists():
                record = json.loads((root / path).read_text())
                if record.get('status') in ('completed', 'prepared'):
                    actual += record['seconds'] * matches[-1]['hourly_usd'] / 3600
    snapshot.write_text(json.dumps(ledgers, indent=2), encoding='utf-8')
    for candidate, directory in (('cnn5', 'head-pilot'), ('cnn2', 'head-pilot-cnn2')):
        status = root / directory / 'status.json'
        stages[candidate] = json.loads(status.read_text()) if status.exists() else {'status': 'not_collected'}
        result = root / directory / 'result.json'
        if result.exists():
            rows[candidate] = json.loads(result.read_text())
    cache_status = root / 'head-pilot/cache-status.json'
    cache = json.loads(cache_status.read_text()) if cache_status.exists() else None
    same_control = (rows['cnn5']['heads']['lr2']['weights_sha256'] == rows['cnn2']['heads']['lr2']['weights_sha256']) if len(rows) == 2 else None
    deltas = {candidate: {metric: result['rows'][candidate]['all'][metric] - result['rows']['lr2']['all'][metric]
                         for metric in ('aupro_005', 'segf1_3sigma')} for candidate, result in rows.items()}
    hybrid_path = root / 'head-hybrid/result.json'
    hybrid = json.loads(hybrid_path.read_text()) if hybrid_path.exists() else None
    summary = {'stage': 'M03a-M04a', 'category': 'fruit_jelly', 'cache': cache, 'heads': stages,
               'completed_candidates': list(rows), 'control_checkpoint_sha_equal': same_control,
               'standalone_deltas': deltas,
               'standalone_mask_guard_failed': [c for c, d in deltas.items() if d['segf1_3sigma'] < -.01],
               'hybrid_followup_completed': hybrid is not None,
               'four_category_screen_completed': False,
               'reserved_compute_usd': reserved, 'estimated_completed_active_compute_usd': actual,
               'combined_pilot_cap_usd': 2.5, 'accuracy_improvement_established': False, 'production_promotion': False}
    (root / 'head-pilot-summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    text = ['# Matched A10 fusion-head pilot', '', 'Date: 2026-12-02. Category: fruit_jelly; seed 0.', '',
            'Two predeclared candidates use the same cross-fitted DINOv3/WRN feature cache and a freshly trained LR2 control.',
            'CNN5 receives four DINO block maps and WRN; CNN2 receives the DINO mean and WRN.',
            'The architecture and input representation change together in the CNN5 comparison.', '',
            'M02 historical comparison remains failed on rice. This independent pilot does not claim historical v6 reproduction.',
            'Fruit_jelly passed the component comparison. The separate rice A10 refit reproduced its bank and 12 stored validation maps exactly.', '',
            'Protocol files: `matched-head-pilot-v1.json` and `matched-head-cnn2-pilot-v1.json` under `configs/experiments/modal/`.',
            'Both candidates were declared before the first real head metrics were observed.', '',
            f"Cache status: **{cache['status'] if cache else 'not collected'}**; phase `{cache.get('phase', '') if cache else ''}`.", '',
            '| Candidate | Controller status | Phase |', '|---|---|---|']
    for candidate, status in stages.items():
        text.append(f"| {candidate} | {status['status']} | {status.get('phase', '')} |")
    text += ['', '## Isolation and selection', '',
             'Banks fit the opposite M00 normal-training fold; each head image is absent from its own bank.',
             'Stable-v2 generates three synthetic variants per normal. Synthetic train/holdout are split by original image ID.',
             'Both heads receive the same deterministic crop sequence. Max 400 optimizer steps; checkpoints are selected',
             'only by weighted BCE on frozen synthetic-holdout crops. Test features/labels are loaded after saving the fitted heads.',
             'Application uses the full-bank A10 DINO checkpoint and WRN maps, with full normal-validation normalization.', '']
    if rows:
        text += ['## Development measurements', '',
                 '| Trial | Head | AU-PRO@0.05 | SegF1 normal-3sigma | SegF1 synthetic threshold | Image AUROC | FPR | Recall |',
                 '|---|---|---:|---:|---:|---:|---:|---:|']
        for candidate, result in rows.items():
            for name in ('lr2', candidate):
                row = result['rows'][name]
                metrics = row['all']
                text.append(f"| {candidate} | {name} | {metrics['aupro_005']:.4f} | {metrics['segf1_3sigma']:.4f} | "
                            f"{row['synthetic_policy']['segf1']:.4f} | {metrics['image_auroc']:.4f} | "
                            f"{metrics['fpr_at_op1']:.1%} | {metrics['recall_at_op1']:.1%} |")
        text += ['', f'Byte-identical LR2 control checkpoints across trials: **{same_control}**.',
                 'The requested 1% image calibration target is limited by the number of normal validation images;',
                 'the full result records effective_fpr, target_met and FP/TN/TP/FN. Observed FPR is not a 1% guarantee.', '']
        delta_text = ', '.join(f"{c} delta {d['segf1_3sigma']:+.4f}" for c, d in deltas.items())
        text += ['## Pilot decision', '',
                 'Both CNNs improve AU-PRO versus LR2, but both fail the standalone normal-3sigma mask safeguard:',
                 delta_text + '.',
                 'Both also lose F1 under the frozen synthetic-holdout threshold. Do not adopt either CNN as the mask generator.',
                 'More true-positive pixels are accompanied by more false-positive pixels; lower synthetic BCE did not ensure real-mask F1.',
                 'The two-configuration standalone head pilot is closed with this negative result; no test-driven threshold sweep follows.', '']
    if hybrid:
        text += ['## Existing v6 composition: post-pilot CPU follow-up', '',
                 'This analysis was registered **after observing the standalone pilot results**, in',
                 '`head-hybrid-followup-v1.json` (commit `6e99c13`). It is not a preregistered pilot success.',
                 'The existing `server_export_v6_hybrid.py` already copies v5 masks unchanged and uses the learned head only for maps.',
                 'No head was refitted and no threshold or morphology was selected here. The frozen v5 recipe supplies',
                 'component validation P95 normalization, maximum fusion, fused validation P95 x 1.3, and MaskRule with mark 0.9.',
                 'AU-PRO below uses native float16 maps, matching the export storage precision.', '',
                 '| Map source | AU-PRO all | AU-PRO regular | AU-PRO shift | SegF1 all, copied masks | ClassF1 all, copied masks |',
                 '|---|---:|---:|---:|---:|---:|']
        for name in ('max-rule', 'lr2', 'cnn5', 'cnn2'):
            row = hybrid['rows'][name]
            text.append(f"| {name} | {row['all']['aupro_005']:.4f} | {row['regular']['aupro_005']:.4f} | "
                        f"{row['shift']['aupro_005']:.4f} | {row['all']['segf1']:.4f} | {row['all']['classf1']:.4f} |")
        row = hybrid['rows']
        delta_lr = row['cnn5']['all']['aupro_005'] - row['lr2']['all']['aupro_005']
        delta_max = row['cnn5']['all']['aupro_005'] - row['max-rule']['all']['aupro_005']
        text += ['', f'CNN5 delta AU-PRO: {delta_lr:+.4f} versus matched LR2, {delta_max:+.4f} versus max-rule.',
                 f"Every exported mask was copied byte-for-byte: **{hybrid['all_copied_masks_byte_identical']}** (80 images, four outputs).",
                 'These are masks reconstructed from stored M02 A10 float16 raw predictions using the frozen v5 policy;',
                 'the SHA check compares copies within this follow-up, not the historical private-submission mask files.',
                 'Unchanged mask F1 follows from identical masks; it is not a learned segmentation improvement.',
                 '**The frozen mask policy rejects 20/20 normal images (FPR 100%) and 60/60 anomalous images in this category.**',
                 'Its ClassF1 of 0.8571 therefore does not establish useful normal-image rejection.',
                 'This mask-derived image decision differs from the calibrated head-score OP in the table above.',
                 'The latter has only 37 calibration normals: requested FPR 1%, effective bound 2.63%, target_met=false.',
                 'CNN5 is a map-only development lead. Four-category screening has not been run; no full-system improvement is established.', '']
    text += ['## Cost and limits', '',
             f'Reserved call envelopes: {reserved:.3f} USD. Estimated completed active compute: {actual:.3f} USD.',
             'Combined pilot ceiling: 2.5 USD (2 USD cache plus 0.5 USD head/runtime checks, account 1).',
             'Active estimates exclude startup, idle, storage and unrecorded failed calls. Controller reservations remain conservative.',
             'Data, maps, learned weights and fitted banks stay in private Modal volumes; only metadata is committed.', '',
             'One already-used development category and one seed do not establish an accuracy improvement.',
             'Four-category screening, additional seeds and new confirmation are still required before promotion.', '']
    Path('reports/17-modal-matched-head-pilot.md').write_text('\n'.join(text), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
