"""Render aggregate comparison plus private onset curves from the 1 N trial."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    out = parser.parse_args().output_dir
    data = json.loads((out/'low_force_summary.json').read_text())['methods']
    names = ['original', 'force4_d3', 'force4_low1_preserve', 'quantile8_d3', 'quantile8_low1_preserve']
    labels = ['Original\nLUT', 'Force4', 'Force4\nlow patch', 'Quantile8', 'Quantile8\nlow patch']
    colors = ['#536d91', '#92bcb0', '#087b61', '#d8b186', '#a75f15']
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))
    values = [data[n]['bands']['below1']['MAE'] for n in names]
    axes[0].bar(range(len(names)), values, color=colors, width=.65)
    axes[0].set_xticks(range(len(names)), labels)
    axes[0].set(title='BSQ <1 N, active only (5,804 points)', ylabel='MAE (N)', ylim=(0, .7))
    for i, value in enumerate(values):
        axes[0].text(i, value+.012, f'{value:.3f}', ha='center', fontsize=10)
    people = list(data['original']['by_person'])
    x = np.arange(len(people))
    for offset, new, base, color, label in [(-.18, 'force4_low1_preserve', 'force4_d3', '#087b61', 'Force4 low patch'),
                                          (.18, 'quantile8_low1_preserve', 'quantile8_d3', '#a75f15', 'Quantile8 low patch')]:
        deltas = [data[new]['by_person'][p]['active']['MAE']-data[base]['by_person'][p]['active']['MAE'] for p in people]
        axes[1].bar(x+offset, deltas, width=.34, color=color, label=label)
    axes[1].axhline(0, color='#687880', lw=.8)
    axes[1].set_xticks(x, people)
    axes[1].set(title='Each person: change from its own baseline', ylabel='Active MAE change (N; negative is better)')
    axes[1].legend(frameon=False, loc='lower left', fontsize=9)
    for axis in axes:
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('One low-force span, preserving the higher-force baseline', fontsize=16, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(out/'low_force_metrics.png', dpi=160)
    plt.close(fig)

    detail_path = out/'low_force_detail.json'
    if not detail_path.exists():
        return
    cases = json.loads(detail_path.read_text())['cases']
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.7))
    styles = [('bsq', '#202a35', '-', 'Measured BSQ'),
              ('force4_d3', '#92bcb0', '--', 'Force4'),
              ('force4_low1_preserve', '#087b61', '-', 'Force4 low patch'),
              ('quantile8_d3', '#d8b186', '--', 'Quantile8'),
              ('quantile8_low1_preserve', '#a75f15', '-', 'Quantile8 low patch')]
    for axis, case in zip(axes.ravel(), cases, strict=True):
        series = {s['key']:s for s in case['series']}
        t = np.asarray(series['bsq']['t'])
        y = np.asarray([np.nan if v is None else v for v in series['bsq']['y']])
        first = np.flatnonzero(y>=.1)
        left = max(float(t[0]), float(t[first[0]])-.08) if len(first) else float(t[0])
        end = np.flatnonzero((t>left) & (y>=2.5))
        right = float(t[end[0]])+.06 if len(end) else left+.5
        right = min(float(t[-1]), max(left+.15, right))
        for key, color, style, label in styles:
            s = series[key]
            axis.plot(s['t'], [np.nan if v is None else v for v in s['y']],
                      color=color, ls=style, lw=1.6, label=label)
        axis.axhline(1, color='#909b9c', ls=':', lw=.8)
        axis.set(xlim=(left, right), ylim=(-.1, 3.3), xlabel='Recording time (s)', ylabel='Force (N)')
        axis.set_title(f"{case['stage']} / {case['side']} finger {case['finger']}\n{case['id']}", fontsize=9, loc='left')
        axis.grid(alpha=.2)
    fig.suptitle('Same six Val recordings: low-force onset detail', fontsize=16, fontweight='bold', y=.99)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='lower center', ncols=3, frameon=False)
    fig.tight_layout(rect=(0, .055, 1, .95))
    fig.savefig(out/'low_force_recordings.png', dpi=160)


if __name__ == '__main__':
    main()
