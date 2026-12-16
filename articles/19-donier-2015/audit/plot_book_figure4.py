"""Plot the Fig. 4 post-stop clock check using saved audit values."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw(folder):
    rows = np.genfromtxt(folder/'prices.csv', delimiter=',', names=True)
    plt.style.use('style.mplstyle')
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.85), sharex=True, sharey=True, layout='constrained')
    for ax, r in zip(axes, (100, 10, 1)):
        data = rows[rows['r'] == r]
        ax.plot(data['t_over_T'], data['nominal_price'], color='#0061ad', label='Диффузия по (7)', lw=1.7)
        ax.plot(data['t_over_T'], data['double_elapsed_price'], color='#dc1821', ls='--', lw=1.55,
                label='Удвоено время после остановки')
        ax.scatter(data['t_over_T'][::3], data['pdf_price'][::3], s=15, color='#222222', zorder=3,
                   label='Зелёная кривая рис. 4')
        ax.set(title=rf'$m_0/J={r}$', xlim=(1, 4), ylim=(.17, .81),
               xticks=[1, 2, 3, 4], xlabel=r'$t/T$')
    axes[0].set_ylabel(r'Средняя цена $y_t/y_T$')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
    for fmt in ('png', 'pdf'):
        fig.savefig(folder/f'figure4_clock.{fmt}', dpi=220,
                    metadata={'CreationDate': None} if fmt == 'pdf' else {})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    draw(parser.parse_args().run)
