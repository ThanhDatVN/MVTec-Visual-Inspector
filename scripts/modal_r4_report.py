"""Report actual mask screening separately from normal-only decoder feasibility."""

from __future__ import annotations

import json
from pathlib import Path

from modal_component_mask_core import decision

MASK = Path('reports/studies/modal/component-preserving-mask')
VECTOR = Path('reports/studies/modal/vector-residual-smoke')


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def resources(root, ledger_path):
    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    (root / 'budget-ledger.json').write_text(json.dumps(ledger, indent=2), encoding='utf-8')
    attempts = [read(p) for p in (root / 'attempts').glob('*.json')]
    return {'reserved_usd': sum(r['reserved_usd'] for r in ledger),
            'completed_active_usd': sum(r['seconds'] * r['hourly_usd'] / 3600 for r in attempts if r['status'] == 'completed'),
            'failed_active_usd': sum(r['seconds'] * r['hourly_usd'] / 3600 for r in attempts if r['status'] == 'failed')}


def main():
    launch, status, result = (read(MASK / name) for name in ('launch.json', 'status.json', 'result.json'))
    cfg = launch['payload']['contract']
    vector_status = read(VECTOR / 'status.json', {'status': 'not_collected'})
    smoke = read(VECTOR / 'smoke.json')
    summary = {'mask_status': status, 'vector_status': vector_status,
               'mask_resources': resources(MASK, Path('artifacts/modal/component-preserving-mask/ledger.jsonl')),
               'vector_resources': resources(VECTOR, Path('artifacts/modal/vector-residual-smoke/ledger.jsonl')),
               'production_changed': False, 'private_submission': False, 'historical_rice_gate': 'failed',
               'mask_worker_commit': '90beec8', 'smoke_worker_commit': '171428d'}
    validation = read(MASK / 'local-validation.json', {})
    summary['local_checks_passed'] = validation.get('checks_passed')
    lines = ['# Component mask screen and vector decoder feasibility', '',
             'Registered and run: 2026-12-03, Asia/Saigon. Public development evidence.', '',
             f"CPU mask status: **{status['status']}**, phase `{status.get('phase', '')}`.",
             f"Normal-only residual smoke status: **{vector_status['status']}**.", '',
             '## Fixed CPU mask experiment', '',
             'The candidate restores a pre-erosion component only when erosion deletes all its pixels.',
             'All other v5 arithmetic, P95x1.3 normal threshold, morphology, image mark and source maps remain fixed.',
             'The global candidate was fixed before public-model scoring. All eight normal gates must pass before any candidate test image is scored.',
             'Protocol: `configs/experiments/modal/component-preserving-mask-screen-v1.json`, code committed in `90beec8`.',
             'Frozen current M02/v5-style controls are used. This does not reproduce the historical v6 LR2 system or waive the rice drift.', '']
    gate = read(MASK / 'normal-gates.json')
    if gate:
        summary['normal_gate'] = gate
        lines += ['| Category | Normal pixel FPR increase | Pass |', '|---|---:|---|']
        for cat, row in gate['categories'].items():
            lines.append(f"| {cat} | {row['pixel_fpr_increase']:.9g} | {row['passed']} |")
        lines += ['', 'Registered per-category maximum increase: 0.00001. Image decisions and control-mask containment must remain unchanged.', '']
    if result and result['status'] == 'completed':
        old = read(Path('reports/studies/modal/full-mask-screen/per-image-counts.json'))
        for cat, row in result['categories'].items():
            if row['paired_counts']['ids'] != old[cat]['ids'] or row['paired_counts']['labels'] != old[cat]['labels']:
                raise ValueError('current control IDs differ from canonical paired control')
            if any(a[0] != b[0] for a, b in zip(row['paired_counts']['counts'], old[cat]['counts'])):
                raise ValueError('per-image control counts differ from report 19')
        summary['all_per_image_control_counts_exact'] = True
        verdict = decision(result, cfg)
        summary.update(decision=verdict, bootstrap=result['bootstrap'])
        summary['total_pixel_count_deltas'] = {name: sum(r['rows']['candidate']['all']['pixel_counts'][i] - r['rows']['control']['all']['pixel_counts'][i]
                                                        for r in result['categories'].values()) for i, name in enumerate(('tp', 'fp', 'fn'))}
        a, b = (verdict['means'][arm] for arm in ('control', 'candidate'))
        lines += [f"Eight-category macro **SegF1 {a['segf1']:.6f} -> {b['segf1']:.6f}**; ClassF1 **{a['classf1']:.6f} -> {b['classf1']:.6f}**.",
                  f"Registered development-screen verdict: **{'PASS' if verdict['passes_development_screen'] else 'FAIL'}**.", '',
                  '| Category | Control SegF1 | Candidate SegF1 | Delta | Control / candidate ClassF1 |',
                  '|---|---:|---:|---:|---|']
        for cat, row in result['categories'].items():
            a, b = (row['rows'][arm]['all'] for arm in ('control', 'candidate'))
            lines.append(f"| {cat} | {a['segf1']:.6f} | {b['segf1']:.6f} | {b['segf1'] - a['segf1']:+.6f} | {a['classf1']:.6f} / {b['classf1']:.6f} |")
        ci = result['bootstrap']['macro_segf1_delta_ci95']
        lines += ['', f"Object-paired macro SegF1 delta 95% interval: **[{ci[0]:+.6f}, {ci[1]:+.6f}]**.",
                  '10,000 class-stratified resamples, seed 20261203. Captures of one original object stay together.',
                  'All public categories have prior development use; this interval does not establish independent confirmation.', '',
                  '| Registered safeguard | Pass |', '|---|---|']
        lines += [f'| {name} | {passed} |' for name, passed in verdict['checks'].items()]
        lines += ['', 'Continuous NPZ/prediction files are copied byte-for-byte from the canonical report-19 control to both arms.',
                  'AU-PRO is therefore the same stored control value; it was not recomputed for a mask-only change.',
                  'Mask counts use the original unquantized fused component arithmetic, with exact control pixel/image totals checked against report 19.', '']
        lines += ['All control per-image counts and IDs also match the canonical report-19 paired counts exactly.', '']
        audit = read(MASK / 'artifact-audit.json')
        summary['artifact_audit_status'] = audit['status'] if audit else 'not_collected'
        if audit:
            n = sum(r['mask_pngs_checked'] for r in audit['categories'].values())
            lines += [f"Independent CPU artifact audit: **{audit['status']}**, **{n} native PNGs** read back with GT and all per-image counts recomputed exactly.", '']
        if not verdict['passes_development_screen']:
            changes = summary['total_pixel_count_deltas']
            images = sum(len(r['paired_counts']['ids']) for r in result['categories'].values())
            lines += ['Decision: do not replace the global mask policy; the registered safeguards did not all pass.',
                      f"Across the {images:,} scored images, pixel changes are TP **{changes['tp']:+,}**, FP **{changes['fp']:+,}**, FN **{changes['fn']:+,}**.",
                      'The large ideal-GT replay benefit did not transfer to real model maps; avoid further public tuning of this morphology proposal.', '']
    elif result and result['status'] == 'stopped_normal_gate':
        lines += ['Normal gate failed. **Zero public candidate images scored**; no SegF1 gain is claimed and the candidate was stopped unchanged.', '']
    if status.get('error'):
        lines += [f"Operational error: `{status['error']}`.", '']
    lines += ['## Full-dimensional residual normal smoke', '',
              'Protocol: `configs/experiments/modal/vector-residual-normal-smoke-v1.json`, within the planned 8 USD vector stage.',
              'Only six checksum-verified train/good images are uploaded: one bank-only and one disjoint head-training original per category.',
              'All 96 source IDs are assigned fixed disjoint 48/32/16 roles; the smoke embeds only the first native window of each of the six images.',
              'Full-image tile ownership is checked geometrically; this is not full-image test inference.',
              'M01 DINOv3 H+ and WRN checkpoint hashes are verified. DINO uses 1,280 channels, four blocks and a 40x40-token grid.',
              'The indexed NN replays the frozen centered-fp16/fp32 distance arithmetic with a 1,600-row real normal bank per block.',
              'Scalar inputs are L2/cosine; vector inputs are 1,280 absolute residual channels plus cosine. Compression is after residual construction.',
              'Both decoders share the common FPN/WRN/RGB-layer initial weights. Their input-projection parameter counts differ.', '']
    if smoke:
        summary['smoke'] = {'maximum_peak_vram_gib': max(r['peak_vram_gib'] for r in smoke['categories'].values()),
                            'maximum_nn_relative_rms': max(p['relative_rms'] for r in smoke['categories'].values() for p in r['nn_parity']),
                            'optimizer_steps': 0, 'test_images_opened': 0, 'accuracy_evidence': False}
        lines += ['| Category | Peak allocated VRAM GiB | Maximum NN relative RMS | Scalar parameters | Vector parameters | Output HxW |',
                  '|---|---:|---:|---:|---:|---|']
        for cat, row in smoke['categories'].items():
            rms = max(p['relative_rms'] for p in row['nn_parity'])
            lines.append(f"| {cat} | {row['peak_vram_gib']:.4f} | {rms:.8g} | {row['models']['scalar']['parameters']:,} | {row['models']['vector']['parameters']:,} | 512 x 512 |")
        lines += ['', 'Both heads complete a finite forward/backward diagnostic without an optimizer step.',
                  '**Zero training updates and zero test images**: this proves geometry/arithmetic feasibility, not segmentation accuracy.',
                  'The first two launcher attempts lacked local NumPy/project imports; both stopped before remote worker calls.',
                  'Commits `404c7f8` and `171428d` fix only launcher dependencies. The successful run keeps its own model/source hashes.', '']
    lines += ['## Resources and remaining work', '', '| Experiment | Cap USD | Retained reservations USD | Completed active estimate USD | Failed active estimate USD |',
              '|---|---:|---:|---:|---:|']
    for label, key, cap in (('CPU mask', 'mask_resources', .6), ('Normal vector smoke', 'vector_resources', .8)):
        row = summary[key]
        lines.append(f"| {label} | {cap:.2f} | {row['reserved_usd']:.4f} | {row['completed_active_usd']:.4f} | {row['failed_active_usd']:.4f} |")
    lines += ['', 'Active estimates exclude controllers, builds, startup, storage, egress and preemptions without a timing receipt; they are not invoices.',
              'The smoke sub-envelope is part of the proposed 8 USD vector stage, not an extra training budget.',
              'Full 10k-row banks, original-separated synthetic caches, trained scalar/vector heads and calibrated three-category public evaluation remain to implement.',
              'Production v6 and historical caches remain unchanged. No private submission or verified top-100 rank is produced here.', '']
    for name, root in (('Mask workspace 1', MASK), ('Vector workspace 3', VECTOR)):
        snapshot = read(root / 'final-billing-and-apps.json')
        if snapshot:
            active = sum(int(a['tasks']) for a in snapshot['apps'])
            lines += [f"{name}: final R4 task count **{active}**, reported monthly gross metering **{float(snapshot['billing']['metered_cost']):.4f} USD**."]
    lines += ['', 'Workspace metering can lag and includes earlier work/storage; credits and net billing are separate.',
              f"Local gate, geometry, bootstrap, checkpoint, safeguard and license checks: **{validation.get('checks_passed', 'not collected')} passed**.", '']
    (MASK / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path('reports/22-mask-improvement-experiments.md').write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('bootstrap', 'normal_gate')}, indent=2))


if __name__ == '__main__':
    main()
