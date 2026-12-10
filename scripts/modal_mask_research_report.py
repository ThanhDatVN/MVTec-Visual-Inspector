"""Rebuild label-aware diagnostics and the implementation-status summary."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('reports/studies/modal/mask-research-20261203')


def main():
    d = json.loads((ROOT / 'diagnostics.json').read_text())
    pilot_root = Path('reports/studies/modal/native-cnn-pilot')
    audit = json.loads((pilot_root / 'artifact-audit.json').read_text())
    # Recheck the private inputs used by the new diagnosis, without downloads.
    for name, expected in audit['files_sha256'].items():
        raw = (Path('artifacts/modal/native-cnn-pilot/audit') / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('private diagnostic input checksum mismatch')
    pilot = json.loads((pilot_root / 'summary.json').read_text())
    cfg_path = Path('configs/experiments/modal/mask-improvement-next-stage-v1.json')
    cfg = json.loads(cfg_path.read_text())
    native_gate = sum(r['native']['oracle_remove_all_normal_masks_segf1'] for r in d['counts'].values()) / len(d['counts'])
    wall = d['boundaries']['wallplugs']['native']['fp_distance_bands_0to4_4to16_16to64_over64']
    can = d['geometry']['can']
    summary = {'role': 'label-aware diagnosis; not new model evaluation',
               'sheet_metal_native_fp_fraction_inside_anomalous_images': d['counts']['sheet_metal']['native']['fraction_fp_inside_anomalous_images'],
               'wallplugs_native_anomalous_fp_fraction_over64px_from_gt': wall[-1] / sum(wall),
               'oracle_remove_all_normal_masks_native_two_category_macro_segf1': native_gate,
               'm02_full_bank_two_category_macro_segf1': pilot['m02_full_bank_context_only']['segf1'],
               'can_gt_score_replay_segf1_v5': can['perfect_binary_gt_score_v5_rule_tau05_replay_segf1'],
               'can_gt_score_replay_segf1_no_erosion': d['can_perfect_score_ablation']['v5_without_erosion']['segf1'],
               'can_quarter_grid_oracle_segf1': can['oracle_arbitrary_quarter_grid_segf1'],
               'private_input_files_rechecked': len(audit['files_sha256']),
               'new_cloud_jobs_launched': 0, 'production_changed': False,
               'prototype_status': 'component-preserving morphology implemented; 5 targeted tests passed',
               'vector_decoder_status': 'design only; no training worker or new accuracy claim',
               'proposed_new_budget_usd': cfg['proposed_new_envelopes_total_usd']}
    inputs = [ROOT / 'diagnostics.json', ROOT / 'sources.json', pilot_root / 'result.json', pilot_root / 'artifact-audit.json', cfg_path,
              Path('scripts/modal_mask_failure_analysis.py'), Path('scripts/modal_component_preserving_mask.py'),
              Path('scripts/modal_mask_research_report.py')]
    summary['inputs_sha256_normalized_lf'] = {
        str(p).replace('\\', '/'): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in inputs}
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    lines = ['# Mask failure mechanisms and next research', '',
             'Measured: 2026-12-03, Asia/Saigon. Existing public development data.', '',
             '**No new detector is evaluated in this report.** Ground-truth-score replay and oracle masks below are label-privileged diagnostics.',
             'No new Modal job was launched. V6 is unchanged. Implementation and budget proposals are in [the mask research plan](../docs/19-mask-improvement-research.md).', '',
             '## False positives within and between images', '',
             '| Category | Arm | FP pixels on normal images | FP pixels on anomalous images | Share on anomalous images | Original SegF1 | Perfect-normal-rejection oracle SegF1 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for cat, rows in d['counts'].items():
        for mode, row in rows.items():
            lines.append(f"| {cat} | {mode} | {row['normal_false_positive_pixels']:,} | {row['anomalous_image_false_positive_pixels']:,} | {row['fraction_fp_inside_anomalous_images']:.2%} | {row['segf1']:.4f} | {row['oracle_remove_all_normal_masks_segf1']:.4f} |")
    lines += ['', f"Perfectly identifying all normal images, then deleting only their masks, gives native macro SegF1 **{native_gate:.4f}**.",
              f"The separately identified M02 full-bank anchor on these categories is **{summary['m02_full_bank_two_category_macro_segf1']:.4f}**.",
              'This oracle holds every anomalous-image mask fixed; it bounds that particular image-gate action, not every possible detector.', '',
              '## Distance of false-positive pixels from real defects', '',
              'Distances are native-pixel Euclidean distances to the nearest GT-positive pixel within the same anomalous image.',
              'Normal images have no defect boundary and are excluded from this distance table.', '',
              '| Category | Arm | FP at distance 0 to 4 | 4 to 16 | 16 to 64 | Over 64 | Normal masks of at most 64 pixels / rejected normals |',
              '|---|---|---:|---:|---:|---:|---|']
    for cat, rows in d['boundaries'].items():
        for mode, row in rows.items():
            bands = row['fp_distance_bands_0to4_4to16_16to64_over64']
            lines.append(f"| {cat} | {mode} | " + ' | '.join(f'{n:,}' for n in bands) +
                         f" | {row['normal_small_mask_images_le64px']} / {row['normal_rejected_images']} |")
    lines += ['', f"On anomalous wallplugs images, **{summary['wallplugs_native_anomalous_fp_fraction_over64px_from_gt']:.2%}** of native FP pixels are more than 64 native pixels from GT.",
              'This supports testing region discrimination and normal-context features; boundary refinement alone does not address these remote false regions.',
              'Tiny normal masks are an area diagnostic; their area alone does not prove that the image-mark code created them.', '',
              '## Ground truth score replay and work-grid geometry', '',
              '| Category | GT-positive pixels | GT components | Median component area | Arbitrary quarter-grid oracle F1 | Perfect-GT-score v5 replay F1 |',
              '|---|---:|---:|---:|---:|---:|']
    for cat, row in d['geometry'].items():
        lines.append(f"| {cat} | {row['ground_truth_pixels']:,} | {row['connected_components']} | {row['component_area_quantiles_10_50_90'][1]:.1f} | {row['oracle_arbitrary_quarter_grid_segf1']:.4f} | {row['perfect_binary_gt_score_v5_rule_tau05_replay_segf1']:.4f} |")
    lines += ['', 'The quarter-grid oracle chooses arbitrary work cells using GT, with exact nearest-upsampling pixel ownership.',
              'Its pooled optimum sorts cells by GT-positive fraction. It excludes morphology and is a representational ceiling, not attainable detector performance.',
              'Perfect-GT-score replay instead supplies the binary GT as a continuous 0/1 map at fixed tau 0.5.',
              'It is not an upper bound for a detector with morphology, because a different pre-morphology map could compensate for erosion.', '',
              '| Can perfect-GT-score replay | Pixel TP | Pixel FP | Pixel FN | F1 |', '|---|---:|---:|---:|---:|']
    variants = {'v5': {'pixel_counts': can['perfect_score_replay_pixel_counts'],
                        'segf1': can['perfect_binary_gt_score_v5_rule_tau05_replay_segf1']}, **d['can_perfect_score_ablation']}
    for name, row in variants.items():
        lines.append(f"| {name} | " + ' | '.join(f'{n:,}' for n in row['pixel_counts']) + f" | {row['segf1']:.4f} |")
    lines += ['', 'The large can replay loss identifies an erosion failure mode on ideal small regions; it does not establish a gain on noisy model maps.',
              'The new prototype restores only components completely deleted by erosion. It has not yet been scored on public model maps.', '',
              '## Validation and scope', '',
              f"All **{len(audit['files_sha256'])}** downloaded mask/bank/metadata inputs were SHA-256 rechecked.",
              'The ground-truth manifests match the scored public splits. No dataset pixels are committed.',
              'Five targeted tests cover the oracle against exhaustive masks, nondivisible grids, morphology preservation and image-decision invariants.',
              'Published-source comparisons and the planned scalar/vector ablation are documented separately; no training or new ranking is claimed.', '']
    Path('reports/21-mask-failure-research.md').write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'inputs_sha256_normalized_lf'}, indent=2))


if __name__ == '__main__':
    main()
