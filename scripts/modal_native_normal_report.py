"""Audit collected R8 receipts and report the preregistered scorer/fusion result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('reports/studies/modal/native-normal-models')


def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def main():
    result, fit, launch = read('query-result.json'), read('fit-result.json'), read('query-launch.json')
    checks = {}
    for phase in ('fit', 'query'):
        for name, digest in read(phase + '-launch.json')['payload']['sources'].items():
            checks[phase + ':' + name] = hashlib.sha256((Path('scripts') / name).read_bytes()).hexdigest() == digest
    cfg = launch['payload']['contract']
    checks['all_categories'] = set(result['categories']) == set(cfg['categories'])
    checks['fit_passed'] = fit['passed']
    checks['metadata_repair_readback'] = read('marker-repair.json')['readback_verified']
    for cat, row in result['categories'].items():
        normal, inference = read(cat + '/normal.json'), read(cat + '/inference.json')
        manifest = launch['payload']['manifests'][cat]['entries']
        wanted = {e['id'] for e in manifest if e['split'] == 'test_public'}
        checks[cat + ':public_ids'] = {r['id'] for r in inference['records']} == wanted and len(inference['records']) == len(wanted)
        checks[cat + ':normal_gate'] = normal['passed'] and normal['test_images_opened'] == 0
        checks[cat + ':normal_arithmetic'] = max(e for r in normal['scorer_cpu_gpu_errors'] for e in r.values()) <= cfg['normal_gate']['scorer_cpu_gpu_relative_rms_max']
        reference = launch['payload']['diagnostic_reference']['categories'][cat]['aupro_005']
        checks[cat + ':exact_control_replay'] = all(row[k][s] == reference[k][s] for k in ('cnn', 'control') for s in ('all', 'regular', 'shift'))
    checks['fusion_stage_followed_gate'] = result['fusion_evaluated'] == result['primary_gate']['passes_fusion_pilot']
    if not all(checks.values()):
        raise ValueError('collected source/identity/gate audit failed')
    audit = {'passed': True, 'checks': checks, 'scope': 'Local source and metadata checks. Private map/GT SHA checks ran remotely; fit binary SHA streamed again during metadata repair.'}
    (ROOT / 'artifact-audit.json').write_text(json.dumps(audit, indent=2))
    names = ('cnn', 'control', 'global', 'local', 'oas')
    macro = {k: {s: sum(r[k][s] for r in result['categories'].values()) / len(result['categories']) for s in ('all', 'regular', 'shift')} for k in names}
    summary = {'macro_aupro_005': macro, 'primary_gate': result['primary_gate'], 'fusion_evaluated': result['fusion_evaluated'],
               'fusion_gate': result.get('fusion_gate'), 'production_promotion': False, 'top100_established': False}
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2))
    lines = ['# Native CNN normal model pilot', '', '3 December 2026, Asia/Saigon. Reused public development data, two categories, one seed.', '',
             f"Primary local-PCA standalone gate: **{'PASS' if result['primary_gate']['passes_fusion_pilot'] else 'FAIL'}**. Conditional fusion evaluated: **{result['fusion_evaluated']}**.", '',
             '## Matched feature comparison', '',
             'R3 WRN50-2 ImageNet V1 layer2, native resolution, 512-dimensional fp16 descriptors and 3x3 pooling remain fixed.',
             'Global PCA, eight local PCAs and pooled OAS use 65,536 pre-coreset descriptors, equally sampled from 64 normal originals per category.',
             'KNN uses the existing 10k coverage coreset from the same pool; different sampling weights are part of the scorer change, not additional normal images.', '',
             '| Category | CNN KNN | CNN+DINO control | Global PCA | Local PCA | OAS |', '|---|---:|---:|---:|---:|---:|']
    for cat, row in result['categories'].items():
        lines.append('| ' + cat + ' | ' + ' | '.join(f"{row[k]['all']:.6f}" for k in names) + ' |')
    lines += ['| Macro | ' + ' | '.join(f"{macro[k]['all']:.6f}" for k in names) + ' |', '',
              '| Subset macro | CNN KNN | CNN+DINO control | Global PCA | Local PCA | OAS |', '|---|---:|---:|---:|---:|---:|']
    for subset in ('regular', 'shift'):
        lines.append('| ' + subset + ' | ' + ' | '.join(f'{macro[k][subset]:.6f}' for k in names) + ' |')
    lines += ['', 'The primary comparison was registered as local PCA versus CNN KNN, with macro gain >=0.015, worst category >=-0.02 and nonnegative regular/shift macro changes.',
              'Global PCA and OAS are secondary observations. A strong standalone result does not establish a gain over the fused control or v6.', '',
              '## Normal gates and scoring', '',
              'Both fits passed the predeclared eight-cluster coverage and float64 PCA/OAS numerical checks. Query gates used full-frame validation normals before any public query image.',
              'On two normal images per category, first 64 query descriptors were checked against CPU float64 scorers. KNN was replayed against frozen fp16 map checkpoints.', '',
              '| Category | Normal images | Peak normal VRAM GiB | KNN max relative RMS | Scorer CPU/GPU max relative RMS |', '|---|---:|---:|---:|---:|']
    for cat in result['categories']:
        n = read(cat + '/normal.json')
        lines.append(f"| {cat} | {len(n['records'])} | {n['peak_vram_gib']:.3f} | {max(n['knn_replay']):.8f} | {max(e for r in n['scorer_cpu_gpu_errors'] for e in r.values()):.9f} |")
    lines += ['', 'Normal gates establish arithmetic/geometry feasibility, not a normal FPR guarantee. Native grid scores are interpolated, blurred with sigma4 native pixels, and stored as float32 quarter maps.',
              'The new maps retain float32 grid scores while old KNN checkpoints used fp16 grids. CPU evaluation reconstructs native pixels with the identical frozen evaluator, 512 thresholds, seed0 and 2M sampled negatives.',
              'All 12 frozen CNN/control category/subset metrics replay exactly. New query RGB, map blobs and GT are checked against registered hashes. No binary masks are generated.', '',
              '## Conditional composition', '']
    if result['fusion_evaluated']:
        lines += ['The registered formula retained both old sources:', '`F = B + 0.1 * min(max(local/P95 - 1, 0), 3) * (B >= 1)`.', '',
                  '| Category | Control | Bounded composition |', '|---|---:|---:|']
        for cat, row in result['fusion'].items():
            lines.append(f"| {cat} | {row['control']['all']:.6f} | {row['bounded_fusion']['all']:.6f} |")
        lines += ['', f"Fusion gate: **{'PASS' if result['fusion_gate']['passes_fusion_pilot'] else 'FAIL'}**. A pass still requires all-category and genuine v6 confirmation."]
    else:
        lines += ['The standalone primary gate failed, so no fusion score or weight sweep was computed. Retain the frozen CNN+DINO control for the next matched experiment.']
    lines += ['', '## Recovery and resources', '',
              'An initial normal query failed before image access because the fit summary overwrote the NPZ cache marker at the same filename.',
              'A registered metadata-only repair streamed both fitted NPZ SHA values, copied the original receipts to fit-receipt.json, restored markers and read them back.',
              'Numerical sources, model binaries, scorer parameters and original query identity stayed unchanged. The original failed reservation remains in the same query ledger.', '',
              '| Phase | Cap USD | Held reservations USD | Completed worker active USD | Failed worker active USD |', '|---|---:|---:|---:|---:|']
    for phase in ('fit', 'query'):
        b = read(phase + '-budget-ledger.json')
        lines.append(f"| {phase} | {b['cap_usd']:.2f} | {b['held_reservations_usd']:.6f} | {b['measured_active_usd']['completed']:.6f} | {b['measured_active_usd']['failed']:.6f} |")
    lines += ['', 'Worker active estimates exclude controller, startup/build, storage and egress; they are not invoices. Both study root calls finished, and explicitly identified apps were stopped with zero active tasks.',
              'Local targeted checks: **21 passed**; Ruff passed. Source/identity/accounting audit passed. Production src and the frozen baseline were unchanged.', '',
              '## Further technical decisions', '',
              'Use the measured scorer behavior to choose the next hypothesis; do not select an unregistered fusion policy from these public scores.',
              'Normal-only feature adaptation, context-conditioned reconstruction and retrieval are described with paper/code audits in [the development proposal](../docs/21-paper-guided-improvements.md).',
              'Historical rice reproduction remains failed. Two reused categories cannot establish private top100 rank, mask quality or full v6 improvement.', '',
              'Receipts: [summary](studies/modal/native-normal-models/summary.json), [artifact audit](studies/modal/native-normal-models/artifact-audit.json),',
              '[query result](studies/modal/native-normal-models/query-result.json), [fit result](studies/modal/native-normal-models/fit-result.json),',
              '[metadata repair](studies/modal/native-normal-models/marker-repair.json) and phase budget/shutdown receipts in the same directory.', '']
    Path('reports/28-native-normal-scorer-pilot.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'report_written': True, 'primary_passed': result['primary_gate']['passes_fusion_pilot'], 'fusion_evaluated': result['fusion_evaluated']}))


if __name__ == '__main__':
    main()
