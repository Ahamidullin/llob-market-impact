"""Draw the Figure 4 overlay and signed residuals using saved CSV tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np


COLORS = {'bid': '#0061ad', 'ask': '#dc1821', 'mid': '#538d27'}
NAMES = {'bid': 'Bid', 'ask': 'Ask', 'mid': 'Средняя цена'}
STYLES = [
    ('pdf', 'Рис. 4 в PDF', dict(lw=4.2, alpha=.34, ls='-')),
    ('replica', 'Исходная реплика', dict(lw=1.35, alpha=.92, ls=(0, (5, 3)))),
    ('variant', 'Удвоенное время + сетка', dict(lw=1.4, ls='-')),
]


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')


def draw(folder):
    curves = read(folder/'curves.csv')
    residuals = read(folder/'residuals.csv')
    plt.style.use('style.mplstyle')
    fig, grid = plt.subplots(3, 2, figsize=(10.8, 8.3), gridspec_kw={'width_ratios': [1.52, 1]})
    fig.subplots_adjust(left=.105, right=.985, bottom=.16, top=.91, wspace=.23, hspace=.17)
    max_delta = np.max(abs(residuals['variant_minus_pdf'][(residuals['window'] == 'after_stop')]))
    limit = np.ceil(max_delta/.002)*.002
    for i, (axes, r) in enumerate(zip(grid, (100, 10, 1))):
        ax, detail = axes
        panel = curves[curves['r'] == r]
        error = residuals[(residuals['r'] == r) & (residuals['window'] == 'after_stop')]
        for name, color in COLORS.items():
            for series, _, options in STYLES:
                rows = panel[(panel['curve'] == name) & (panel['series'] == series)]
                for segment in np.unique(rows['segment']):
                    line = rows[rows['segment'] == segment]
                    ax.plot(line['t_over_T'], line['price_over_yT'], color=color, **options)
            rows = error[error['curve'] == name]
            detail.plot(rows['t_over_T'], rows['variant_minus_pdf'], color=color, lw=1.5)
        ax.axvline(1, color='.6', lw=.8, ls=':', zorder=0)
        detail.axhline(0, color='.6', lw=.8, ls=':', zorder=0)
        ax.set(xlim=(0, 4), ylim=(0, 1.2), xticks=[0, 1, 2, 3, 4], yticks=[0, .5, 1],
               ylabel=rf'$m_0/J={r}$')
        detail.set(xlim=(1.1, 3.9), ylim=(-limit, limit), xticks=[1.5, 2, 2.5, 3, 3.5])
        detail.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        for item in axes:
            item.tick_params(top=True, right=True, labelbottom=i==2)
        if i == 2:
            ax.set_xlabel(r'$t/T$')
            detail.set_xlabel(r'$t/T$')
    grid[0, 0].set_title(r'Котировки и средняя цена в единицах $y_T$', pad=9, fontsize=11)
    grid[0, 1].set_title(r'Вариант минус PDF в единицах $y_T$', pad=9, fontsize=11)
    fig.legend([Line2D([0], [0], color=color, lw=1.7) for color in COLORS.values()],
               list(NAMES.values()), loc='lower center', bbox_to_anchor=(.5, .012),
               ncols=3, frameon=False)
    fig.legend([Line2D([0], [0], color='.22', **opts) for _, _, opts in STYLES],
               [label for _, label, _ in STYLES], loc='lower center', bbox_to_anchor=(.5, .053),
               ncols=3, frameon=False)
    for fmt in ('png', 'pdf'):
        fig.savefig(folder/f'figure4_overlay.{fmt}', dpi=220, bbox_inches='tight',
                    metadata={'CreationDate': None} if fmt == 'pdf' else {})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    draw(parser.parse_args().run)
