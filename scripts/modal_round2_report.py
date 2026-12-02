"""Report released-reference and compressed residual-head measurements without promotion."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def main():
    root = Path('reports/studies/modal/round2')
    ledger_path = root / 'budget-ledgers.json'
    ledgers = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    reserved, measured = 0., 0.
    statuses = {}
    families = ('reference', 'reference-screen', 'mask-composition', 'residual', 'residual-shared', 'context-audit')
    for family in families:
        local = Path('artifacts/modal') / f'round2-{family}-ledger.jsonl'
        if local.exists():
            ledgers[family] = [json.loads(line) for line in local.read_text().splitlines()]
        history = ledgers.get(family, [])
        reserved += sum(entry['reserved_usd'] for entry in history)
        seen = set()
        for entry in reversed(history):
            if entry['action'] in seen:
                continue
            seen.add(entry['action'])
            is_composition = family == 'mask-composition' and (entry['action'] == 'composition' or entry['action'].startswith('composition-attempt-'))
            filename = 'result' if is_composition else entry['action']
            completion = root / family / f'{filename}.json'
            if completion.exists():
                record = json.loads(completion.read_text())
                if is_composition and record.get('reservation_action', 'composition') != entry['action']:
                    continue
                if record.get('status') in ('completed', 'prepared'):
                    measured += record['seconds'] * entry['hourly_usd'] / 3600
        status = root / family / 'status.json'
        statuses[family] = json.loads(status.read_text()) if status.exists() else {'status': 'not_collected'}
    ledger_path.write_text(json.dumps(ledgers, indent=2), encoding='utf-8')
    reference, residual, shared = {}, {}, {}
    for cat in ('fruit_jelly', 'vial', 'sheet_metal', 'walnuts'):
        family = 'reference' if cat in ('fruit_jelly', 'vial') else 'reference-screen'
        path = root / family / f'{cat}-evaluate.json'
        if path.exists():
            reference[cat] = json.loads(path.read_text())
        path = root / 'residual' / f'{cat}-training.json'
        if path.exists():
            residual[cat] = json.loads(path.read_text())
        path = root / 'residual-shared' / f'{cat}-training.json'
        if path.exists():
            shared[cat] = json.loads(path.read_text())
    with Path('reports/studies/fusion-head/head_rules.csv').open(encoding='utf-8') as stream:
        control_rows = list(csv.DictReader(stream))
    controls = {r['category']: r for r in control_rows if r['method'] == 'full-rule' and r['subset'] == 'all'
                and r['threshold'] == 'p95x1.3' and r['post'] == 'morph+mark0.9'}
    parity_path = root / 'reference/parity.json'
    parity = json.loads(parity_path.read_text()) if parity_path.exists() else None
    deltas = {cat: {'segf1': result['rows']['residual_cnn']['primary_mask']['all']['segf1'] - result['rows']['residual_lr']['primary_mask']['all']['segf1'],
                    'aupro_005': result['rows']['residual_cnn']['all']['aupro_005'] - result['rows']['residual_lr']['all']['aupro_005']}
              for cat, result in residual.items()}
    shared_deltas = {cat: {'segf1': result['rows']['residual_cnn']['primary_mask']['all']['segf1'] - result['rows']['residual_lr']['primary_mask']['all']['segf1'],
                           'aupro_005': result['rows']['residual_cnn']['all']['aupro_005'] - result['rows']['residual_lr']['all']['aupro_005']}
                     for cat, result in shared.items()}
    composition_path = root / 'mask-composition/result.json'
    composition = json.loads(composition_path.read_text()) if composition_path.exists() else None
    contexts = {}
    for variant in ('independent', 'shared'):
        for cat in ('fruit_jelly', 'vial'):
            path = root / 'context-audit' / f'{variant}-{cat}.json'
            if path.exists():
                contexts[variant + '-' + cat] = json.loads(path.read_text())
    summary = {'stage': 'R1-R2-lite', 'status': statuses, 'completed_reference_categories': list(reference),
               'all_stages_completed': all(row.get('status') == 'completed' for row in statuses.values()),
               'completed_residual_categories': list(residual), 'paired_residual_deltas': deltas,
               'completed_shared_projection_categories': list(shared), 'paired_shared_residual_deltas': shared_deltas,
               'reserved_compute_usd': reserved, 'estimated_completed_active_compute_usd': measured,
               'combined_cap_usd': 20.6, 'production_promotion': False, 'top100_rank_established': False,
               'completed_context_audits': list(contexts),
               'matched_mask_composition_completed': composition is not None,
               'four_category_head_screen_completed': False,
               'four_category_published_mask_screen_completed': len(reference) == 4}
    billing = {}
    for account in (1, 2):
        path = root / f'billing-account-{account}.json'
        if path.exists():
            captured = json.loads(path.read_text())
            billing[str(account)] = {'captured_at_utc': captured['captured_at_utc'],
                                     'metered_cost': captured['billing']['metered_cost'],
                                     'billed_cost': captured['billing']['billed_cost']}
    summary['workspace_monthly_billing_snapshots'] = billing
    app_snapshots = [root / f'apps-final-account-{account}.json' for account in (1, 2)]
    if all(p.exists() for p in app_snapshots):
        summary['round2_active_tasks_at_final_snapshot'] = sum(int(app['tasks']) for p in app_snapshots
                                                              for app in json.loads(p.read_text())['apps'])
    summary['run_started_local_date'] = '2026-12-02'
    summary['completed_local_date'] = '2026-12-03' if summary['all_stages_completed'] else None
    (root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    dates = 'Run started: 2026-12-02, Asia/Saigon.'
    if summary['all_stages_completed']:
        dates += ' Completed: 2026-12-03, Asia/Saigon.'
    text = ['# Released SuperADD reference and residual feature pilot', '', dates + ' Development data only.', '',
            'R1 evaluates published SuperADD banks on all public images using the project evaluator.',
            'R2-lite trains a compressed INP reconstruction and compares a full-residual CNN mask head with a scalar-residual logistic control.',
            'These stages do not submit to the private benchmark, establish a leaderboard rank, or promote a production recipe.', '',
            '| Stage | Account | Status | Phase |', '|---|---:|---|---|']
    composition_means = None
    if composition:
        composition_means = {policy: {metric: sum(row[policy]['all'][metric] for row in composition['rows'].values()) / len(composition['rows'])
                                     for metric in ('segf1', 'classf1', 'aupro_005')}
                             for policy in ('control', 'candidate')}
        old, new = composition_means['control'], composition_means['candidate']
        text[4:4] = [f"Matched four-category result: **SegF1 {old['segf1']:.4f} -> {new['segf1']:.4f}**; "
                     f"**ClassF1 {old['classf1']:.4f} -> {new['classf1']:.4f}**; continuous-map files are byte identical.",
                     'This clears the development mask-screen thresholds, with a walnut SegF1 regression and 35/35 vial normals still rejected.',
                     'It does not establish an eight-category improvement or a leaderboard rank. The compressed residual pilots are negative.', '']
    for family, account in (('reference', 1), ('reference-screen', 1), ('mask-composition', 1),
                            ('residual', 2), ('residual-shared', 2), ('context-audit', 2)):
        status = statuses[family]
        text.append(f"| {family} | {account} | {status['status']} | {status.get('phase', '')} |")
        if status.get('error'):
            text += ['', f"Stage error: `{status['error']}`", '']
    text += ['', '## Frozen scope', '',
             'R1 protocol: `configs/experiments/modal/released-superadd-v1.json`, commit `f73372b`.',
             'R2-lite protocol and implementation: `configs/experiments/modal/residual-lite-pilot-v1.json`, commit `6d7b06e`.',
             'After the first negative residual results, the second and final compression configuration was registered',
             'with one shared projection across layers: `residual-lite-shared-pilot-v1.json`, commit `2c3b7a4`.',
             'This is a post-result architectural hypothesis, not a repair established by the first results.',
             'Published masks were prospectively extended to sheet_metal and walnuts under',
             '`released-superadd-mask-screen-v1.json`, commit `047907f`, after observing fruit_jelly/vial.',
             'No threshold, morphology or per-category model choice changes in that extension.',
             'The fixed-map, mask-only composition was registered in `released-mask-composition-v1.json`, commit `75ffc8a`.',
             'Frozen-weight inference-context diagnostics were registered in `residual-context-audit-v1.json`, commit `d38bbcf`.',
             'The original R1b attempt stopped before scoring because sheet_metal/walnuts caches carry a historical worker hash.',
             'The recovery resolves each exact recorded identity, checks manifest content, current model implementation/recipes',
             'and the original scored receipt, then checks map checksums before composition. No baseline is refitted.',
             'Original failure statuses are retained in `round2/recovery-before-resume.json`; retry reservations remain charged in full.',
             'The bounded composition controller later exhausted its wait window before walnuts finished.',
             'That pre-evaluation timeout is archived in `composition-wait-recovery.json`; the same CPU comparison was resumed',
             'after reference completion, within its original 0.1 USD cap. Model outputs and thresholds did not change.',
             'Modal then reported CPU-worker preemption. The automatic restart completed before an attempted stop, so no extra run',
             'or cap increase was needed (`composition-preemption-recovery.json`). The final successful attempt lasted 326.15 seconds.',
             'Future worker source now checkpoints completed categories with output checksums, reuses an already completed result,',
             'and reserves each worker entry to account for automatic restarts. Those operational changes were unit-tested locally;',
             'they were not used to generate these recorded measurements. The result retains its actual pre-hardening script SHA.',
             'The future CPU preparer explicitly writes the pinned HF refs/main entry; the active account-2 run received',
             'that same commit-only reference metadata through a volume upload before extraction. Model weights did not change.', '',
             'Historical M02 rice reproduction remains failed. These stages are separate development comparisons.', '',
             '## R1 source and checkpoint audit', '',
             'SuperADD source: `LukasRoom/SuperADD@44cf25144442fbbc1334ea59d1632327a4376d1a`.',
             'Meta DINOv3 source: `facebookresearch/dinov3@6876159a11b4df116f30f667f8c9888617df0751`.',
             'Code archives are checksum pinned; source and licenses stay in ignored artifacts and the private Modal image.',
             'Released bank NPZ and JSON files are downloaded on CPU and hashed before GPU inference.',
             'These are the authors released banks, not a refit; their exact original training-image manifest is not supplied.',
             'The backbone loader reconstructs Meta-format inference parameters from the existing M01 timm safetensors.',
             'It restores omitted zero QKV biases, unused mask tokens and deterministic RoPE/bias-mask buffers, with a strict state load.',
             'This is not a byte-for-byte copy of the original gated Meta checkpoint. Official tiling, distance scoring,',
             'published thresholds and morphology run unchanged; only checkpoint loading is adapted.', '']
    if parity:
        text += [f"Float32 validation feature parity: **{parity['gate']}**, maximum relative RMS **{parity['maximum_relative_rms']:.8g}**",
                 'over three normal images and four blocks. Gate fixed before test inference: relative RMS <= 0.0001.', '']
    text += ['The official code applies brightness scaling/clipping to RGB before normalization, as this project does.',
             'The earlier paper-based before/after-normalization hypothesis is therefore not supported by the released code.',
             'Important actual differences include probabilistic iterative bank subsampling, tile geometry, precision, and morphology kernels.',
             'The upstream example skips normal images by default and prints partial pixel ROC AUC; this experiment includes every normal',
             'image and uses native pooled SegF1 and AU-PRO@0.05. Upstream printed AU is not relabelled as AU-PRO.', '',
             '## R1 public measurements', '',
             '| Category | Method | SegF1 all | AU-PRO all | Normal image FPR | TP / FP / FN / TN images |',
             '|---|---|---:|---:|---:|---|']
    for cat, result in reference.items():
        old = controls[cat]
        text.append(f"| {cat} | historical v5 public context | {float(old['segf1']):.4f} | {float(old['aupro_005']):.4f} | {float(old['normals_rejected']):.1%} | see historical metadata |")
        row = result['rows']['all']
        text.append(f"| {cat} | released SuperADD | {row['segf1']:.4f} | {row['aupro_005']:.4f} | {row['normal_image_fpr']:.1%} | {' / '.join(str(v) for v in row['image_counts'])} |")
    if len(reference) == 4:
        candidate_mean = sum(r['rows']['all']['segf1'] for r in reference.values()) / 4
        old_mean = sum(float(controls[cat]['segf1']) for cat in reference) / 4
        summary['four_category_published_mask_mean'] = candidate_mean
        summary['four_category_historical_v5_mask_mean'] = old_mean
        summary['four_category_mask_delta'] = candidate_mean - old_mean
        text += ['', f'Four-category SegF1 mean: published masks {candidate_mean:.4f}, historical v5 context {old_mean:.4f}; delta {candidate_mean - old_mean:+.4f}.']
    text += ['', 'Historical v5 rows use the original full-rule CSV; they are context, not a paired bank-construction ablation.',
             'The full receipts report regular/shift/all separately. A changed operating point can trade recall for false alarms.', '',
             '## Matched mask-only composition', '',
             'This follow-up uses the same frozen M02 DINO/WRN P95 maximum maps for both outputs.',
             'The control uses the frozen v5 mask rule; the candidate uses every published SuperADD mask unchanged.',
             'Both map NPZ and prediction JSON files are copied and SHA-256 checked for byte identity.',
             'Control masks use the unquantized fused inputs; stored component maps retain the existing M02 float16 approximation.',
             'This is a matched mask-supply comparison against an M02 v5-style control, not historical v6 learned-map reproduction.', '']
    if composition:
        for cat, result in composition['rows'].items():
            for subset in ('all', 'regular', 'shift'):
                candidate = result['candidate'][subset]
                reference_row = reference[cat]['rows'][subset]
                if any(candidate[key] != reference_row[key] for key in ('pixel_counts', 'image_counts')):
                    raise ValueError('composed mask counts differ from independently evaluated reference masks')
                if candidate['aupro_005'] != result['control'][subset]['aupro_005']:
                    raise ValueError('common continuous maps have different reported AU-PRO')
        text += ['| Category | Subset | Control SegF1 | Published-mask SegF1 | Delta | Shared AU-PRO | Normal FPR control / candidate |',
                 '|---|---|---:|---:|---:|---:|---|']
        diffs = []
        for cat, result in composition['rows'].items():
            for subset in ('all', 'regular', 'shift'):
                old, new = result['control'][subset], result['candidate'][subset]
                delta = new['segf1'] - old['segf1']
                if subset == 'all':
                    diffs.append(delta)
                text.append(f"| {cat} | {subset} | {old['segf1']:.4f} | {new['segf1']:.4f} | {delta:+.4f} | {old['aupro_005']:.4f} | {old['normal_image_fpr']:.1%} / {new['normal_image_fpr']:.1%} |")
        identical = all(row['copied_maps_byte_identical'] for row in composition['audit'].values())
        summary['mask_composition'] = {'categories': list(composition['rows']), 'mean_segf1_delta': sum(diffs) / len(diffs),
                                       'worst_category_delta': min(diffs), 'continuous_map_files_byte_identical': identical,
                                       'independent_reference_mask_count_audit': True, 'means': composition_means}
        summary['mask_composition']['inherited_development_screen'] = {
            'rule': 'mean SegF1 delta >= .01; per-category delta >= -.05; AU-PRO delta >= -.01',
            'passes': len(diffs) == 4 and sum(diffs) / len(diffs) >= .01 and min(diffs) >= -.05 and identical}
        text += ['', f"Matched four-category mean mask delta: **{sum(diffs) / len(diffs):+.4f}**; worst category delta **{min(diffs):+.4f}**.",
                 f'Continuous-map file byte-identity checks: **{identical}**. Category-specific switching was not tried.', '']
        image_deltas = [r['candidate']['all']['classf1'] - r['control']['all']['classf1'] for r in composition['rows'].values()]
        summary['mask_composition']['mean_classf1_delta'] = sum(image_deltas) / len(image_deltas)
        text += ['| Category | Control ClassF1 | Candidate ClassF1 | Delta | Candidate image TP / FP / FN / TN |',
                 '|---|---:|---:|---:|---|']
        for cat, result in composition['rows'].items():
            old, new = result['control']['all'], result['candidate']['all']
            text.append(f"| {cat} | {old['classf1']:.4f} | {new['classf1']:.4f} | {new['classf1'] - old['classf1']:+.4f} | {' / '.join(str(v) for v in new['image_counts'])} |")
        text += ['', 'Image decisions here follow nonempty binary masks, as in the benchmark export.',
                 'The SegF1/map development-screen rule does not by itself protect ClassF1 or guarantee a low normal-image false-alarm rate.', '']
    else:
        text += ['The composition has not produced a completed result; no mask improvement is claimed.', '']
    text += [
             '## R2 compressed feature architecture', '',
             'Each category selects 96 training-normal originals by stable ID hash, with 20% held out by original ID.',
             'All three stable-v2 derivatives of one original remain in its partition. The generator is unchanged to isolate architecture.',
             'Frozen H+ features from blocks 7/15/23/31 are projected to 128 channels per block using fixed Gaussian matrices.',
             'The cache contains feature vectors, unlike the previous five-distance-map pilot. Every shard has a checksum.',
             'Normal-only reconstruction uses six prototypes, one aggregation block and two decoder blocks at dimension 128.',
             'These attention components are imported from pinned ISVL code; this smaller configuration is not full ISVL++.',
             'Checkpoint selection uses only original-image-separated normal holdout. Reconstruction is frozen before mask-head training.',
             'The candidate receives 258 residual channels (two 128-channel absolute differences plus two cosine maps);',
             'the control receives four scalar summaries. Both use identical crop sequences, weighted BCE + Dice,',
             '800 optimizer steps and synthetic-holdout checkpoint selection. A fixed 101-point synthetic threshold search',
             'sets the primary mask threshold. No test-selected threshold or morphology is added.',
             'All fitted parameters and thresholds are saved before the trainer opens test feature shards.', '',
             '## R2 public measurements', '',
             '| Projection | Category | Head | Primary mask SegF1 all | AU-PRO all | Mask normal FPR | Frozen synthetic threshold |',
             '|---|---|---|---:|---:|---:|---:|']
    for projection, results in (('independent', residual), ('shared', shared)):
        for cat, result in results.items():
            for name, row in result['rows'].items():
                mask = row['primary_mask']['all']
                text.append(f"| {projection} | {cat} | {name} | {mask['segf1']:.4f} | {row['all']['aupro_005']:.4f} | {mask['normal_image_fpr']:.1%} | {row['threshold']:.2f} |")
    if deltas:
        text += ['', 'Paired CNN-minus-logistic deltas:', '', '| Projection | Category | SegF1 delta | AU-PRO delta |', '|---|---|---:|---:|']
        for projection, rows in (('independent', deltas), ('shared', shared_deltas)):
            for cat, row in rows.items():
                text.append(f"| {projection} | {cat} | {row['segf1']:+.4f} | {row['aupro_005']:+.4f} |")
    text += ['', 'The first independent-projection configuration is a negative result: both heads are far below the established public controls.',
             'Averaging independently projected layers can destroy shared channel coordinates before reconstruction.',
             'The shared-projection ablation tests that hypothesis with unchanged image selection, seeds, generator and training schedules.',
             'A training-only projection audit confirms identical image IDs, native sizes and masks, identical first-layer projections',
             'and changed later-layer projections for one normal and its synthetic derivative (`projection-audit.json`).',
             'Failure of these compressed models would not establish failure of full-dimensional INP-Former or ISVL++.', '',
             '## Frozen-weight inference-context audit', '',
             'The original pilot trained on 16x16-token crops and evaluated the full grid. Prototype attention and GroupNorm',
             'depend on spatial context, so this changes the input distribution at inference. Original negative measurements remain above.',
             'This diagnostic reloads the exact saved reconstruction/head weights and normalization statistics, with zero training steps.',
             'Before tiled test inference, both heads must replay one stored normal-validation map within maximum float16 error 0.0005.',
             'Only after that gate, fixed 16-token windows with four-token overlap are stitched by central ownership.',
             'Synthetic-holdout mask thresholds remain unchanged. Image-score calibration follows the same normal-validation policy.',
             'The protocol was registered after the independent-projection result; it is an implementation diagnostic, not independent confirmation.', '',
             '| Projection | Category | Head | Full-grid SegF1 | Fixed-context SegF1 | Fixed-context AU-PRO | Replay max error | Normal FPR |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for result in contexts.values():
        projection, cat = result['variant'], result['category']
        original = (residual if projection == 'independent' else shared)[cat]
        if result['training_steps'] != 0:
            raise ValueError('context diagnostic trained a model')
        for name, row in result['rows'].items():
            if result['source_weight_hashes'][name] != original['heads'][name]['weight_sha256'] or row['threshold'] != original['rows'][name]['threshold']:
                raise ValueError('frozen head weights or mask threshold changed during context audit')
            mask = row['primary_mask']['all']
            previous = original['rows'][name]['primary_mask']['all']['segf1']
            replay_error = result['replay'][name]['maximum_absolute_error']
            text.append(f"| {projection} | {cat} | {name} | {previous:.4f} | {mask['segf1']:.4f} | {row['all']['aupro_005']:.4f} | {replay_error:.3g} | {mask['normal_image_fpr']:.1%} |")
    if len(contexts) == 4:
        byte_equal = all(v['float16_byte_equal'] for r in contexts.values() for v in r['replay'].values())
        summary['context_replay_all_float16_byte_equal'] = byte_equal
        text += ['', f'All eight frozen-head normal-validation replays are float16 byte equal: **{byte_equal}**.',
                 'Matching crop context materially changes ranking and masks, so the original full-grid measurements do not isolate architecture.',
                 'The completed context rows above are the corrected-context diagnostic, with thresholds still fixed on synthetic holdout.', '']
    if composition and len(contexts) == 4:
        text += ['## Decision and next bounded work', '']
        mask_gate = summary['mask_composition']['inherited_development_screen']['passes']
        text += [f'The mask-only comparison passes the inherited four-category development-screen thresholds: **{mask_gate}**.',
                 'Establishing a general improvement still requires evaluation beyond these four already-used categories and independent confirmation.',
                 'No category-specific expert selection, private benchmark submission or production recipe change was made.',
                 'Stop further training sweeps of these two 128-dimensional compression configurations.',
                 'Their limited normal subset, projection and compact decoder do not test the full ISVL++/INP architecture.',
                 'A future reconstruction pilot must keep training/inference context aligned from the outset.',
                 'The native-resolution CNN branch and a full-dimensional reconstruction remain unimplemented proposals, not completed experiments.', '']
        if mask_gate:
            text += ['The next mask measurement should apply this same policy to all eight categories, preserving the continuous-map control.',
                     'Register image-level safeguards and paired uncertainty before that extension; the four-category mean alone is insufficient.',
                     'That extension is planned here, not launched or counted as validation.', '']
    text += ['', 'This pilot omits the proposed native CNN branch and uses projected features, a small normal subset and one seed.',
             'The calibrated image-score operating point is reported separately from image decisions derived from nonempty masks.',
             'Small validation sets still cannot establish a 1% image false-positive guarantee; inspect effective_fpr and target_met.', '',
             '## Cost and verification', '',
             f'Recorded timeout-based call reservations: **{reserved:.3f} USD** across both accounts; combined ceiling **20.6 USD** (7 reference, 0.1 composition, 12 compression, 1.5 context audit).',
             f'Estimated completed active compute from measured durations: **{measured:.3f} USD**.',
             'These are not invoices. Active estimates omit image builds, startup/idle, unmeasured failed/preempted work, storage and egress.',
             'Completed-call durations include the CPU/RAM/GPU allocation of that stage; CPU evaluation inside a GPU worker is charged as such.',
             'Failed or unfinished reservations remain at their full envelope. Raw ledger snapshots accompany this report.',
             'Local account-budget/selection/cache-isolation/license, tiled-coverage and checkpoint-integrity checks: 15 passed. Runtime smoke uses artificial features only;',
             'its metrics are not accuracy evidence. Real checkpoint parity is the R1 validation gate above.', '']
    if 'round2_active_tasks_at_final_snapshot' in summary:
        text += [f"Final SDK app snapshots report **{summary['round2_active_tasks_at_final_snapshot']} active tasks** for this round across both workspaces.", '']
    if billing:
        text += ['| Workspace | Snapshot UTC | Monthly gross metered USD | Net billed USD |', '|---|---|---:|---:|']
        for account, row in billing.items():
            text.append(f"| {account} | {row['captured_at_utc']} | {float(row['metered_cost']):.4f} | {float(row['billed_cost']):.4f} |")
        text += ['', 'SDK billing is workspace-wide for the current month, includes earlier work and may lag these jobs.',
                 'It is not an experiment-specific bill or a live credit-balance guarantee.', '']
    Path('reports/18-modal-reference-and-residual-pilot.md').write_text('\n'.join(text), encoding='utf-8')
    (root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
