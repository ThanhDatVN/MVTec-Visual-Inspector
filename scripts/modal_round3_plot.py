"""Export scientific figures from final Round 3 JSON receipts only."""

from __future__ import annotations

import json
from pathlib import Path


def read(study):
    return json.loads((Path('reports/studies/modal') / study / 'result.json').read_text())


def main():
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    eight = read('round3-eight')
    resources = read('round3-gpu-extension')
    parity = read('round3-h100-parity')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    ax = axes[0, 0]
    labels = ['Context\n(global vs context)', 'Adapter\n(cosine vs adapted)', 'Decoder\n(plain vs dropout)']
    controls, candidates = [], []
    for study, control, candidate in [('round3-context', 'global', 'context'), ('round3-adapter', 'cosine', 'adapter'), ('round3-decoder', 'plain', 'noisy')]:
        rows = read(study)['categories']
        controls.append(np.mean([r[control]['all'] for r in rows.values()]))
        candidates.append(np.mean([r[candidate]['all'] for r in rows.values()]))
    x = np.arange(3)
    for offset, values, label, color in [(-.18, controls, 'Matched control', '#56758a'), (.18, candidates, 'Candidate', '#dd8742')]:
        bars = ax.bar(x + offset, values, .34, label=label, color=color)
        ax.bar_label(bars, fmt='%.3f', fontsize=9, padding=3)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, .65), ylabel='Macro AU-PRO@0.05', title='A. Three isolated two-category studies')
    ax.legend(frameon=False, fontsize=9)
    ax.text(.02, .97, '264 reused public images; controls differ by study', transform=ax.transAxes, va='top', fontsize=9)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)

    ax = axes[0, 1]
    cats = list(eight['categories'])
    values = [100 * (r['aupro_005']['bounded']['all'] - r['aupro_005']['control']['all']) for r in eight['categories'].values()]
    bars = ax.bar(np.arange(len(cats)), values, color=['#338f75' if v >= 0 else '#ce674e' for v in values])
    ax.bar_label(bars, fmt='%+.2f', fontsize=8, padding=3)
    ax.axhline(0, color='#3f4a52', linewidth=.8)
    ax.axhline(-2, color='#a03c36', linewidth=1, linestyle='--', label='Worst-category gate: -2 pp')
    ax.set(xticks=np.arange(len(cats)), xticklabels=cats, ylabel='AU-PRO change (percentage points)',
           title='B. Fixed 7B bounded composition versus B')
    ax.tick_params(axis='x', labelrotation=35, labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    delta = np.mean(values)
    ax.text(.02, .97, f'1,084 public images; macro delta {delta:+.2f} pp', transform=ax.transAxes, va='top', fontsize=9)
    ax.margins(y=.23)

    ax = axes[1, 0]
    keys = ['a10_reference', 'a100_40gb', 'a100_80gb_reference', 'h100']
    labels = ['A10', 'A100 40GB', 'A100 80GB', 'H100']
    values = [resources[k]['steady_forward_usd_per_image'] * 1000 for k in keys]
    bars = ax.bar(labels, values, color=['#8b9fae', '#648ca0', '#4f738d', '#338f75'])
    ax.bar_label(bars, fmt='$%.3f', padding=3, fontsize=9)
    ax.set(ylabel='USD per 1,000 steady forwards', ylim=(0, max(values) * 1.25),
           title='C. Native 7B forward cost on one normal frame')
    ax.text(.02, .97, '3 repeats; GPU + 4 CPU + 64 GiB; startup excluded', transform=ax.transAxes, va='top', fontsize=9)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    labels, values, passed, correlations = [], [], [], []
    for cat, group in parity['categories'].items():
        prefix = 'S' if cat == 'sheet_metal' else 'W'
        for i, row in enumerate(group['records']):
            for li, check in enumerate(row['layers']):
                labels.append(f'{prefix}{i}-{38+li}')
                values.append(check['relative_rms'] * 100)
                passed.append(check['passed'])
                correlations.append(check['pearson'])
    bars = ax.bar(labels, values, color=['#338f75' if p else '#ce674e' for p in passed])
    ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
    ax.axhline(1, color='#3f4a52', linestyle='--', linewidth=1, label='Registered RMS gate: 1%')
    ax.set(ylabel='Normal-map relative RMS (%)', ylim=(0, max(values) * 1.25),
           title='D. H100 reuse of A100-fitted PCA: normal-map gate')
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(axis='x', labelrotation=30, labelsize=8)
    ax.text(.02, .97, f'S=sheet, W=wall; two normals, layers38/39\nPearson range {min(correlations):.6f}-{max(correlations):.6f}',
            transform=ax.transAxes, va='top', fontsize=8)
    fig.suptitle('Round 3 evidence: paired public metrics and normal-only compute checks', fontsize=15)
    target = Path('reports/figures')
    target.mkdir(parents=True, exist_ok=True)
    fig.savefig(target / 'round3-comparison.png', dpi=160)
    fig.savefig(target / 'round3-comparison.svg', metadata={'Date': None})
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3), constrained_layout=True)
    mask_delta = [100 * (r['masks']['bounded']['all']['segf1'] - r['masks']['control']['all']['segf1']) for r in eight['categories'].values()]
    bars = axes[0].barh(cats, mask_delta, color=['#338f75' if d >= 0 else '#ce674e' for d in mask_delta])
    axes[0].bar_label(bars, fmt='%+.2f', padding=3, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].axvline(0, color='#3f4a52', linewidth=.8)
    axes[0].set(xlabel='SegF1 change (percentage points)', xlim=(-32, 32), title='A. Bounded 7B mask changes versus B')
    studies = [('B control', eight, 'control'), ('Bounded 7B', eight, 'bounded')]
    extra_path = Path('reports/studies/modal/round3-max3/result.json')
    if extra_path.exists():
        studies.append(('Max of 3', read('round3-max3'), 'max3'))
    colors = ['#4f738d', '#dd8742', '#7c9d79']
    x = np.arange(len(studies))
    for i, metric in enumerate(('aupro', 'segf1', 'classf1')):
        values = []
        for _label, data, key in studies:
            if metric == 'aupro':
                values.append(np.mean([r['aupro_005'][key]['all'] for r in data['categories'].values()]))
            else:
                values.append(np.mean([r['masks'][key]['all'][metric] for r in data['categories'].values()]))
        bars = axes[1].bar(x + (i - 1) * .24, values, .23, label={'aupro': 'AU-PRO', 'segf1': 'SegF1', 'classf1': 'ClassF1'}[metric], color=colors[i])
        axes[1].bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
    axes[1].set(xticks=x, xticklabels=[s[0] for s in studies], ylim=(0, 1), ylabel='Eight-category macro', title='B. Ranking and binary-mask metrics')
    axes[1].legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle('Mask-quality tradeoff: fixed normal-calibrated P95 x 1.3 and v5 morphology', fontsize=14)
    fig.savefig(target / 'round3-mask-tradeoff.png', dpi=160)
    fig.savefig(target / 'round3-mask-tradeoff.svg', metadata={'Date': None})
    plt.close(fig)
    for path in target.glob('round3-*.svg'):
        path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines()) + '\n', encoding='utf-8', newline='\n')
    print('Exported Round3 comparison and mask-tradeoff figures (.png and .svg)')


if __name__ == '__main__':
    main()
