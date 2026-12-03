"""Metrics-only loss and calibration plots for the trained residual pilot."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('reports/studies/modal/vector-residual-fit')


def main():
    launch = json.loads((ROOT / 'launch.json').read_text())
    cfg = launch['payload']['contract']
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), constrained_layout=True)
    for i, cat in enumerate(cfg['categories']):
        training = ROOT / f'{cat}-train.json'
        if not training.exists():
            raise ValueError('collect all fitted training receipts first')
        fit = json.loads(training.read_text())
        for name, color in (('scalar', '#2166ac'), ('vector', '#b35806')):
            axes[i, 0].plot([r['step'] for r in fit['curves']], [r[name] for r in fit['curves']], label=name, color=color)
            best = fit['best'][name]
            axes[i, 0].scatter([best['step']], [best['loss']], color=color, marker='*', s=70, zorder=4)
            curves = json.loads((ROOT / cat / f'{name}-calibration-curves.json').read_text())
            f1 = []
            for family in ('stable', 'ring'):
                rows = [r for r in curves['synthetic'] if r['family'] == family]
                tp, fp = (np.sum([r[k] for r in rows], axis=0) for k in ('tp', 'fp'))
                positives = sum(r['positives'] for r in rows)
                f1.append(2 * tp / np.maximum(1, tp + fp + positives))
            thresholds = cfg['calibration']['thresholds']
            worst = np.min(f1, axis=0)
            axes[i, 1].plot(thresholds, worst, label=name, color=color)
            # Mark thresholds satisfying BOTH normal gates, including per-original/family grouping.
            from modal_vector_fit_common import calibrate

            for index, threshold in enumerate(thresholds):
                normal = [{**r, 'above': [r['above'][index]]} for r in curves['normal']]
                synth = [{**r, 'tp': [r['tp'][index]], 'fp': [r['fp'][index]]} for r in curves['synthetic']]
                selected = calibrate(normal, synth, {**cfg['calibration'], 'thresholds': [threshold]})
                if selected['reason'] != 'no_normal_feasible_threshold':
                    axes[i, 1].scatter(threshold, worst[index], color=color, s=16, zorder=4)
        axes[i, 0].set(title=cat + ' checkpoint selection', xlabel='Optimizer step', ylabel='Held-out BCE + Dice loss')
        axes[i, 1].set(title=cat + ' native calibration', xlabel='Probability threshold', ylabel='Worst synthetic-family F1', ylim=(-.02, 1.02))
        axes[i, 1].axhline(cfg['calibration']['minimum_worst_family_synthetic_f1'], color='#555555', linestyle=':', linewidth=1)
        for axis in axes[i]:
            axis.grid(alpha=.18)
            axis.legend(frameon=False, fontsize=8)
    fig.suptitle('Scalar vs vector residuals — held-out selection diagnostics\nStars: selected checkpoint; dots: thresholds meeting both empirical normal gates', fontsize=12)
    target = Path('reports/figures/vector_residual_training.png')
    fig.savefig(target, dpi=160)
    plt.close(fig)
    print(target)


if __name__ == '__main__':
    main()
