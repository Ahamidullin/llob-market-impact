"""Zoom into the initial Fig. 4 relaxation and show the effect of cancellation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw(folder):
    plt.style.use('style.mplstyle')
    data = np.genfromtxt(folder/'early_prices.csv', delimiter=',', names=True)
    pdf = np.genfromtxt(folder/'pdf_vertices.csv', delimiter=',', names=True)
    stats = json.loads((folder/'checks.json').read_text())
    fig, ax = plt.subplots(figsize=(7.8, 4.7), layout='constrained')
    ax.plot(pdf['t_over_T'], pdf['price'], color='.15', lw=1.5, label='Векторная линия рис. 4')
    ax.plot(data['t_over_T'], data['stable'], color='#0061ad', label='Диффузия с удвоенным временем')
    ax.plot(data['t_over_T'], data['rounded'], color='#dc1821', ls='--', lw=1.65,
            label='Свёртка после вычитания в float64')
    ax.plot(data['t_over_T'], data['rounded_euler'], color='#7b4087', ls='-.', lw=1.55,
            label='Шаговая диффузия после вычитания')
    t = stats['at']
    ax.vlines(t, *stats['vector_range'], color='black', linewidth=2.2, zorder=5)
    ax.scatter(t, stats['model'], color='#0061ad', zorder=5)
    ax.set(xlim=(1, 1.09), ylim=(.69, .985), xlabel=r'$t/T$', ylabel=r'Средняя цена $y_t/y_T$',
           title=r'$m_0/J=100$ сразу после остановки')
    ax.legend(loc='upper right', frameon=False, fontsize=9)
    for fmt in ('png', 'pdf'):
        fig.savefig(folder/f'figure4_early.{fmt}', dpi=220,
                    metadata={'CreationDate': None} if fmt == 'pdf' else {})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    draw(parser.parse_args().run)
