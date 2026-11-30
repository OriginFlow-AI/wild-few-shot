"""Render aggregate extrapolation errors without exposing recording samples."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    out = parser.parse_args().output_dir
    data = json.loads((out/'extrapolation_summary.json').read_text())
    bins = ['0-1%', '1-2%', '2-5%', '5-10%', '10-20%']
    styles = {'clamp': ('#536d91', 'Boundary clamp'),
              'tangent': ('#b27724', 'Endpoint tangent'),
              'secant10': ('#087b61', 'Last 10% secant'),
              'cubic': ('#a4395b', 'Cubic continuation')}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    for axis, family, title in zip(axes, ['force4','quantile8'], ['Force-based 4 spans','AD-quantile 8 spans']):
        for method, (color, label) in styles.items():
            values = [data['fixed_val_upper_active'][family][method][band]['MAE_N'] for band in bins]
            axis.plot(bins, values, marker='o', ms=4, color=color, label=label)
        axis.set_title(title)
        axis.set_xlabel('Excess AD / observed calibration AD span')
        axis.set_yscale('log')
        axis.grid(alpha=.2, which='both')
        axis.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('MAE (N, log scale)')
    fig.suptitle('Extrapolation beyond the upper calibration bound', fontsize=16, fontweight='bold', y=.98)
    fig.text(.5,.88,'Fixed Val: 22,527 out-of-range active points / 50 recordings / 8 people',ha='center',color='#536673')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncols=4,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.84))
    fig.savefig(out/'extrapolation_errors.png',dpi=160)


if __name__=='__main__':
    main()
