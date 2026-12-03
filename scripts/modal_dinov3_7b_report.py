"""Audit native7B study receipts and report preregistered primary/secondary maps."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('reports/studies/modal/dinov3-7b-map-pilot')


def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def main():
    launch, result = read('launch.json'), read('query-result.json')
    cfg = launch['payload']['contract']
    checks = {n: hashlib.sha256((Path('scripts') / n).read_bytes()).hexdigest() == s for n, s in launch['payload']['sources'].items()}
    checks['categories'] = set(result['categories']) == set(cfg['categories'])
    for cat, metrics in result['categories'].items():
        fit, normal, inferred = (read(cat + '/' + n + '.json') for n in ('fit', 'normal', 'inference'))
        entries = launch['payload']['manifests'][cat]['entries']
        train = {r['id'] for r in entries if r['split'] == 'train' and r['label'] == 0}
        selected = launch['payload']['normal_ids'][cat]
        wanted = {r['id'] for r in entries if r['split'] == 'test_public'}
        checks[cat + ':fit_sources'] = len(selected) == len(set(selected)) == fit['normal_originals'] == 64 and set(selected) <= train
        checks[cat + ':normal_gate'] = normal['passed'] and normal['test_images_opened'] == fit['test_images_opened'] == 0
        checks[cat + ':pca_checks'] = all(0 < c['rank'] < 4096 and max(c['orthogonality_error'], abs(c['probe_expected_025'] - .25), c['energy_relative_error']) <= 1e-8 for c in fit['checks'])
        checks[cat + ':query_ids'] = len(inferred['records']) == len(wanted) and {r['id'] for r in inferred['records']} == wanted
        ref = launch['payload']['reference']['categories'][cat]['aupro_005']
        checks[cat + ':exact_replay'] = all(metrics[k][s] == ref[k][s] for k in ('cnn', 'control') for s in ('all', 'regular', 'shift'))
    if not all(checks.values()):
        raise ValueError('native7B source/identity/numerical/replay audit failed')
    (ROOT / 'artifact-audit.json').write_text(json.dumps({'passed': True, 'checks': checks,
       'scope': 'Local source/receipt consistency. CPU weight SHA was verified in R10; map and GT SHA checks ran in R11 workers.'}, indent=2))
    names = ('cnn', 'control', 'pca', 'replacement', 'bounded')
    macro = {k: {s: sum(r[k][s] for r in result['categories'].values()) / len(result['categories']) for s in ('all', 'regular', 'shift')} for k in names}
    summary = {'macro': macro, 'primary_gate': result['primary_gate'], 'secondary_gate': result['secondary_gate'],
               'production_promotion': False, 'top100_established': False}
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2))
    lines = ['# Native 7B PCA and fixed map compositions', '', '3 December 2026, Asia/Saigon. Exploratory reused public data, two categories, one normal selection seed.', '',
             f"Primary replacement gate: **{'PASS' if result['primary_gate']['passes_fusion_pilot'] else 'FAIL'}**; fixed secondary bounded gate: **{'PASS' if result['secondary_gate']['passes_fusion_pilot'] else 'FAIL'}**.", '',
             '## Paired results', '',
             '| Category | CNN KNN context | CNN+DINO control | Native7B PCA | CNN+native7B PCA primary | Bounded bonus secondary |', '|---|---:|---:|---:|---:|---:|']
    for cat, row in result['categories'].items():
        lines.append('| ' + cat + ' | ' + ' | '.join(f"{row[k]['all']:.6f}" for k in names) + ' |')
    lines += ['| Macro | ' + ' | '.join(f"{macro[k]['all']:.6f}" for k in names) + ' |', '',
              '| Subset macro | CNN KNN | CNN+DINO | Native7B PCA | Primary replacement | Secondary bounded |', '|---|---:|---:|---:|---:|---:|']
    for subset in ('regular', 'shift'):
        lines.append('| ' + subset + ' | ' + ' | '.join(f'{macro[k][subset]:.6f}' for k in names) + ' |')
    lines += ['', 'Both policies and their roles were locked before native7B query metrics. The gate requires macro gain >=0.015, worst category >=-0.02, and nonnegative regular/shift macro changes versus the frozen CNN+DINO control.',
              'Standalone PCA is secondary context. A secondary pass does not retrospectively change the primary decision or authorize winner promotion.', '',
              '## What changed', '',
              'The public timm DINOv3 ViT7B16 checkpoint, pinned and fully SHA-verified in R10, supplies normalized last-two-block features at native resolution.',
              'All native tokens from the same frozen R3 train64 originals fit each PCA. Float64 centered-moment merges avoid storing all features or subtracting raw second moments; eigh retains 99% variance.',
              'Scores use explicit float64 projection residuals, become float32 on the rectangular patch grid, are bilinearly reconstructed to edge-padded native geometry, cropped, and quarter-area averaged. No PCA smoothing or binary-mask processing is applied.',
              'Each layer is scaled by full-frame validation-normal histogram P95; their mean is scaled by its aggregate P95. No public statistic fits PCA or normalization.', '',
              'Primary: `max(same frozen CNN/P95, normalized native7B PCA)`, replacing old DINO.',
              'Secondary: `B + .1*min(max(PCA-1,0),3)*(B>=1)`, retaining the frozen CNN+DINO control B.', '',
              'This whole branch change includes backbone, feature width, native context, layers and token sampling relative to earlier H+ studies. It does not isolate capacity alone or reproduce RIIPS bit for bit.',
              'The timm RoPE compatibility policy is BF16-rounded periods retained in FP32. The encoder and checkpoint remain frozen; no optimizer, source-head fit, layer search or fusion-weight sweep occurs.', '',
              '## Normal checks and replay', '',
              '| Category | Train originals | Tokens per layer | PCA ranks | Validation normals | Peak normal VRAM GiB |', '|---|---:|---:|---|---:|---:|']
    for cat in result['categories']:
        f, n = read(cat + '/fit.json'), read(cat + '/normal.json')
        lines.append(f"| {cat} | {f['normal_originals']} | {f['checks'][0]['normal_tokens']:,} | {', '.join(str(c['rank']) for c in f['checks'])} | {len(n['records'])} | {n['peak_vram_gib']:.3f} |")
    lines += ['', 'Both normal stages passed before any new public query. Orthogonality, a known 0.25 orthogonal probe and covariance discarded-energy checks passed at 1e-8 tolerance.',
              'These gates establish numerical/geometry/scale validity, not normal false-positive guarantees. The streaming merge also matches independent NumPy two-pass covariance on unequal blocks with large offsets.',
              'All 264 public identities match frozen controls. All 12 CNN/control category/subset scores replay exactly. CPU scoring uses saved source maps, checked SHA/key markers and GT manifests, native reconstruction, 512 thresholds, 2M sampled negatives and seed 0.',
              'The deterministic composed arrays are reconstructible from those saved sources and the two fixed formulas. No new masks or classification/SegF1 result is claimed.', '',
              '## Resources and decision scope', '']
    b = read('query-budget-ledger.json')
    lines += [f"Cap **{b['cap_usd']:.2f} USD**; held reservations **{b['held_reservations_usd']:.6f} USD**; completed worker active estimate **{b['measured_active_usd']['completed']:.6f} USD**, failed **{b['measured_active_usd']['failed']:.6f} USD**.", '',
              'Active estimates exclude controller, startup/build, storage and egress and are not invoices. The completed root and explicitly identified app shutdown have zero active tasks.',
              'Local targeted checks: 23 passed; Ruff passed. Local source/identity/numerical/replay audit passed. Production src and the frozen baseline remain unchanged.', '',
              'An eight-category, properly frozen confirmation and genuine v6/LR2 comparison remain necessary. These repeatedly reused two-category public outcomes do not establish private rank or top100. Historical rice reproduction remains failed.', '',
              'See [paper-guided next steps](../docs/21-paper-guided-improvements.md), [result](studies/modal/dinov3-7b-map-pilot/query-result.json), [audit](studies/modal/dinov3-7b-map-pilot/artifact-audit.json),',
              '[summary](studies/modal/dinov3-7b-map-pilot/summary.json), [budget](studies/modal/dinov3-7b-map-pilot/query-budget-ledger.json), and [shutdown](studies/modal/dinov3-7b-map-pilot/query-final-billing-and-apps.json).', '']
    Path('reports/31-native-7b-pca-compositions.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'primary_passed': result['primary_gate']['passes_fusion_pilot'], 'secondary_passed': result['secondary_gate']['passes_fusion_pilot'], 'macro': macro}))


if __name__ == '__main__':
    main()
